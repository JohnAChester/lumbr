"""Build the final project deliverable zip (#28).

Usage (CPU only, standard library):
    python scripts/package_deliverable.py
    python scripts/package_deliverable.py --merge origin/some-branch   # include unmerged PRs

Writes data/deliverable/Group10_Lumbr_Final_Deliverable/ and the .zip beside it (data/ is
git-ignored). Contents:

    README.md               technical report for the archive   <- docs/deliverable/README.md
    1_Final_Report/         report .docx/.pdf                  <- data/deliverable/inputs/*report*
    2_Project_Proposal/     the repo's proposal (+ .pdf from inputs/*proposal* or *RAG_Assistant*)
    3_Presentation/         deck .pptx/.pdf                    <- data/deliverable/inputs/*presentation*
    4_Source_Code/lumbr/    `git archive` of --ref (plus any --merge refs): committed files only
    4_Source_Code/demo_site/  the Lumbr files of the personal_site repo at --site-ref
    5_Prototype/            run scripts, ask.py, README        <- docs/deliverable/
    5_Prototype/sample_data/  sample_passages.jsonl            <- data/drive/processed/

Source code comes from git objects, never the working tree, so untracked drafts and local data can't
leak in. The script fails if a file looks like it holds a key or token.
"""
from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NAME = "Group10_Lumbr_Final_Deliverable"
DOCS = REPO / "docs" / "deliverable"
SAMPLE = REPO / "data" / "drive" / "processed" / "sample_passages.jsonl"
PROPOSAL = "Group10-Lumbr_RAG_Assistant.docx"

# Key shapes for the services this project uses (HF, OpenAI-compatible, Anthropic, AWS, GitHub).
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[ps]_[A-Za-z0-9]{30,}"
                    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----")
TEXT_EXT = {".py", ".md", ".txt", ".json", ".jsonl", ".ipynb", ".ts", ".tsx", ".yaml", ".yml", ".toml",
            ".sh", ".ps1", ".conf", ".service", ".csv", ".mdx", ".css", ""}


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def merged_tree(repo: Path, ref: str, merges: list[str]) -> str:
    """The tree of `ref` with each of `merges` merged in, without touching any branch or the index."""
    commit = git(repo, "rev-parse", ref).decode().strip()
    tree = git(repo, "rev-parse", f"{ref}^{{tree}}").decode().strip()
    for other in merges:
        out = subprocess.run(["git", "-C", str(repo), "merge-tree", "--write-tree", commit, other],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise SystemExit(f"{other} does not merge cleanly into {ref}:\n{out.stdout}")
        tree = out.stdout.split()[0]
        # a throwaway commit so the next merge has a base; it's unreferenced and never pushed
        commit = git(repo, "commit-tree", tree, "-p", commit, "-p", other,
                     "-m", f"deliverable: merge {other}").decode().strip()
    return tree


def extract(repo: Path, treeish: str, dest: Path, paths: list[str] | None = None) -> int:
    data = git(repo, "archive", "--format=tar", treeish, *(["--", *paths] if paths else []))
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = [m for m in tar.getmembers() if m.isfile() or m.isdir()]
        tar.extractall(dest, members=members, filter="data")
    return sum(m.isfile() for m in members)


def copy_inputs(inputs: Path, dest: Path, pattern: str) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    got = []
    for f in sorted(inputs.glob("*")) if inputs.exists() else []:
        if f.is_file() and re.search(pattern, f.name, re.I):
            shutil.copy2(f, dest / f.name)
            got.append(f.name)
    return got


def scan_secrets(root: Path) -> list[str]:
    hits = []
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in TEXT_EXT and SECRET.search(f.read_bytes()):
            hits.append(str(f.relative_to(root)))
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/main", help="lumbr ref to archive (default origin/main)")
    ap.add_argument("--merge", action="append", default=[], help="also merge this ref in (repeatable)")
    ap.add_argument("--site-repo", type=Path, default=REPO.parent / "personal_site")
    ap.add_argument("--site-ref", default="origin/main")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "deliverable")
    args = ap.parse_args()

    inputs = args.out / "inputs"
    root = args.out / NAME
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    missing = []

    # (4) source code
    tree = merged_tree(REPO, args.ref, args.merge)
    src = root / "4_Source_Code" / "lumbr"
    src.mkdir(parents=True)
    n_src = extract(REPO, tree, src)
    site_files = [p for p in git(args.site_repo, "ls-tree", "-r", "--name-only", args.site_ref)
                  .decode().splitlines() if "lumbr" in p.lower()]
    site = root / "4_Source_Code" / "demo_site"
    site.mkdir(parents=True)
    n_site = extract(args.site_repo, args.site_ref, site, site_files)
    shutil.copy2(DOCS / "DEMO_SITE.md", site / "README.md")

    # (1) report, (2) proposal, (3) presentation
    if not copy_inputs(inputs, root / "1_Final_Report", r"report"):
        missing.append("final report (inputs/*report*.docx|pdf)")
    prop = root / "2_Project_Proposal"
    prop.mkdir()
    shutil.copy2(src / PROPOSAL, prop / PROPOSAL)
    if not copy_inputs(inputs, prop, r"(proposal|RAG_Assistant).*\.pdf$"):
        missing.append("proposal PDF (inputs/*RAG_Assistant*.pdf)")
    if not copy_inputs(inputs, root / "3_Presentation", r"presentation"):
        missing.append("presentation (inputs/*presentation*.pptx|pdf)")

    # (5) prototype and sample data; the top-level technical report
    proto = root / "5_Prototype"
    (proto / "sample_data").mkdir(parents=True)
    shutil.copy2(DOCS / "PROTOTYPE.md", proto / "README.md")
    for f in ("run_demo.ps1", "run_demo.sh", "ask.py"):
        shutil.copy2(DOCS / f, proto / f)
    shutil.copy2(SAMPLE, proto / "sample_data" / SAMPLE.name)
    shutil.copy2(DOCS / "README.md", root / "README.md")

    leaks = scan_secrets(root)
    if leaks:
        raise SystemExit("possible secrets, not zipped:\n  " + "\n  ".join(leaks))

    zpath = args.out / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                info = zipfile.ZipInfo.from_file(f, Path(NAME) / f.relative_to(root))
                if f.suffix == ".sh":
                    info.external_attr = 0o755 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, f.read_bytes(), compresslevel=9)

    merged = f" + {', '.join(args.merge)}" if args.merge else ""
    print(f"source: {args.ref}{merged} ({n_src} files); demo site: {args.site_ref} ({n_site} files)")
    for d in sorted(p for p in root.iterdir()):
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d.is_dir() else d.stat().st_size
        print(f"  {d.name:<22} {size / 1e6:7.1f} MB")
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")
    if missing:
        print("\nMISSING (put the files in " + str(inputs) + " and re-run):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()
