# Demo search server

The demo site (Vercel) calls the B0 search service at **https://api.johnchester.dev**. The service runs on one
AWS Lightsail server, because the full corpus and indexes (~7 GB) don't fit a Vercel function.

| | |
|---|---|
| Server | Lightsail, plan `large_3_0` (8 GB RAM, 2 vCPU, 160 GB), Ubuntu 24.04, us-east-1a, $44/month. Restored on 2026-12-06 from a snapshot of the original 4 GB instance `lumbr-search` (`medium_3_0`, $24/month) |
| Address | static IP `lumbr-search-ip`, DNS A record `api` on Cloudflare (DNS only, not proxied) |
| Firewall | 22 from John's IP only (plus Lightsail browser SSH); 80 and 443 open |
| Backups | manual Lightsail snapshot of the 4 GB instance, taken 2026-12-06 before the move to 8 GB (rebuild from this folder otherwise) |
| Monitoring | external uptime check on `/health`, email to John |
| Updates | unattended security upgrades; automatic reboot at 09:00 UTC (4 am ET) when one needs it |
| AWS access | IAM user `lumbr-dev` from [`aws/iam-cli-user.yaml`](aws/iam-cli-user.yaml): Lightsail in us-east-1 only, no root |

## How a request flows

```
Vercel site --HTTPS + Bearer key--> nginx :443 (Let's Encrypt, 10 req/s per IP, burst 20)
            --> uvicorn 127.0.0.1:8000 (systemd lumbr-search, user lumbr) --> B0: BM25 (Lucene) + R4 (FAISS fp16), RRF
```

`/retrieve` and `/passages` need `Authorization: Bearer <LUMBR_BACKEND_KEY>`. The key lives in
`/etc/lumbr/backend.env` (root-only) and in Vercel. `/health` is public.

## Files

| File | Installed as |
|---|---|
| [`lightsail/setup.sh`](lightsail/setup.sh) | run once on a fresh server |
| [`lightsail/lumbr-search.service`](lightsail/lumbr-search.service) | `/etc/systemd/system/lumbr-search.service` |
| [`lightsail/lumbr-pin.service`](lightsail/lumbr-pin.service) | `/etc/systemd/system/lumbr-pin.service` |
| [`lightsail/warmup.sh`](lightsail/warmup.sh) | `/usr/local/lib/lumbr/warmup.sh` |
| [`lightsail/nginx-lumbr.conf`](lightsail/nginx-lumbr.conf) | `/etc/nginx/sites-available/lumbr` (certbot then adds HTTPS) |
| [`lightsail/52lumbr-auto-reboot`](lightsail/52lumbr-auto-reboot) | `/etc/apt/apt.conf.d/52lumbr-auto-reboot` |
| [`lightsail/nginx-ratelimit.conf`](lightsail/nginx-ratelimit.conf) | `/etc/nginx/conf.d/lumbr-ratelimit.conf` |
| [`aws/iam-cli-user.yaml`](aws/iam-cli-user.yaml) | CloudFormation stack `lumbr-iam-cli-user` (us-east-1) |

## Why it's set up this way

- **8 GB plan (since 2026-12-06).** The tuning below was done on the 4 GB plan, where the process held ~1.5 GB
  and the rest was page cache for the 1.1 GB FAISS index and the BM25 postings, with ~1.5 GB left available.
  The move to 8 GB leaves ~4.6 GB available with everything cached, so another service can share the box.
  Anything else run here must have a systemd memory cap and a lower priority, so it can't push the indexes
  out of the cache. Measured after the move: 150 sequential k=1 calls, median 0.25 s, max 0.31 s. Swap (2 GB)
  is a safety net and normally unused.
- **CPU-only PyTorch.** `pip install -e ".[demo,demo-b0]"` pulls the CUDA build by default. On this server it
  loaded unused GPU libraries, used ~5 GB more disk, and pushed the index out of RAM, so some queries took
  8-60 s. `setup.sh` installs the CPU wheel first.
- **FAISS index locked in RAM (`lumbr-pin`).** Every query scans the whole 1.13 GB index. Even with CPU torch,
  only ~0.7 GB of file pages stayed in the active cache, so parts of the index were pushed out and re-read from
  disk. Batches stalled for 25-30 s, with 23-36% I/O pressure. `vmtouch -l` locks the file in RAM, and
  `LUMBR_JVM_HEAP=512m` hands ~0.5 GB back to the page cache (Lucene uses mmap, not the heap). After the fix,
  150 sequential k=1 calls at ~5 req/s all returned in 0.44 s or less.
- **Swap after a reboot is expected.** With the index locked, the kernel moves ~1 GB of the process's cold
  memory (unused library pages) to swap to keep the indexes cached. Measured after a reboot: 100 k=1 calls,
  max 0.35 s, only ~25 MB swapped back in. Watch `pswpin` in `/proc/vmstat` if latency ever drifts.
- **Warm-up at start.** Right after a start, the first queries paid for random disk reads (up to 60 s).
  `warmup.sh` reads the indexes sequentially and runs 20 queries before systemd marks the service started.
  A cold start takes ~3.5 minutes; after that, queries take ~0.2 s on the server and ~0.3 s end to end.

## Common tasks

Deploy a new version of `main`:

```bash
ssh ubuntu@52.86.172.3
sudo -u lumbr bash -c 'cd /srv/lumbr/app && git pull -q && /srv/lumbr/venv/bin/pip install -q -e ".[demo,demo-b0]"'
sudo -u lumbr /srv/lumbr/venv/bin/python -c "import torch; print(torch.__version__)"   # must end in +cpu
sudo systemctl restart lumbr-search    # ~3.5 min, warm-up included
```

Check on it:

```bash
curl -s https://api.johnchester.dev/health
sudo systemctl status lumbr-search
sudo journalctl -u lumbr-search -n 50
```

New artifacts (needs the HF login on the server; delete the token afterwards):

```bash
sudo -u lumbr -H /srv/lumbr/venv/bin/hf download johnchester/lumbr-demo-b0 --repo-type dataset --local-dir /srv/lumbr/artifacts
sudo systemctl restart lumbr-search
```

SSH refused: John's IP changed. Update the port 22 rule (Lightsail console, or `PutInstancePublicPorts` as
`lumbr-dev`).

## Rebuild from scratch

1. Create the instance and static IP above, import the SSH key, and set the firewall.
2. `scp ~/.lumbr/backend_key ubuntu@<ip>:/tmp/backend_key`, then run `lightsail/setup.sh` on the server.
3. Follow the manual steps it prints: HF login and download, start the service, DNS record, certbot.
4. Faster alternative: restore the snapshot as a new instance and move the static IP to it. Done on 2026-12-06
   (4 GB to 8 GB). What to expect:
   - **Firewall rules don't come with the snapshot.** The new instance starts with 22 open to everyone and no 443.
     Set them as above before moving the IP.
   - **The SSH host key changes** (new keys on first boot), so SSH warns that the key changed. Check the
     fingerprint in Lightsail's browser SSH (`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`) before trusting it.
   - **The restored disk is slow until every block has been read once.** Right after the move, searches peaked at
     1.5 s. Reading every file once fixes it:
     `sudo nice -n 19 ionice -c3 find /srv/lumbr -type f -exec cat {} + > /dev/null` (8.8 GB, over 10 minutes).
   - Let the new instance warm up for ~5 minutes before moving the static IP, so downtime is about a minute.
