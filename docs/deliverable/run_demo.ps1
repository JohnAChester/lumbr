# Run the Lumbr search service locally over the sample data (Windows PowerShell).
#   powershell -ExecutionPolicy Bypass -File run_demo.ps1
# First run: creates .venv, installs lumbr, builds artifacts/ (5-15 min). Later runs start at once.
# Native tools (pip, python) are checked by exit code: in Windows PowerShell 5.1, "Stop" would turn
# any warning they print on stderr into a fatal error.
$ErrorActionPreference = "Continue"
$Here = $PSScriptRoot
$Src = Resolve-Path (Join-Path $Here "..\4_Source_Code\lumbr")
$Venv = Join-Path $Here ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$Art = Join-Path $Here "artifacts"

function Find-Python {
    # The first Python 3.11+ found (onnxruntime 1.32 needs 3.11): the py launcher's versions first,
    # then python on PATH.
    $candidates = @(@("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("py", "-3"),
                    @("python"), @("python3"))
    foreach ($c in $candidates) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $exe = & $c[0] $c[1..9] -c "import sys; print(sys.executable) if sys.version_info >= (3, 11) else None" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return "$exe".Trim() }
    }
    throw "Python 3.11 or newer is needed (https://www.python.org/downloads/)"
}

if (-not (Test-Path $Py)) {
    $Base = Find-Python
    Write-Host "Creating the virtual environment with $Base ..."
    & $Base -m venv $Venv
    if ($LASTEXITCODE -or -not (Test-Path $Py)) { throw "could not create $Venv" }
    & $Py -m pip install -q --disable-pip-version-check --upgrade pip
    Write-Host "Installing lumbr and the demo service (a few minutes)..."
    & $Py -m pip install -q --disable-pip-version-check -e "$Src[demo,demo-build]"
    if ($LASTEXITCODE) { Remove-Item -Recurse -Force $Venv; throw "pip install failed" }
}

if (-not (Test-Path (Join-Path $Art "config.json"))) {
    Write-Host "Building the artifacts from the sample passages (5-15 minutes on a CPU)..."
    & $Py (Join-Path $Src "demo\build\build_artifacts.py") --passages (Join-Path $Here "sample_data\sample_passages.jsonl") --out $Art
    if ($LASTEXITCODE) { throw "build_artifacts failed" }
}

# Separate step, so a run stopped here resumes without rebuilding. Reads the 100 dev questions
# (0.4 MB question file from Hugging Face) to set the similarity filter's threshold.
$Config = Get-Content (Join-Path $Art "config.json") -Raw | ConvertFrom-Json
if ($null -eq $Config.threshold) {
    Write-Host "Picking the similarity threshold from the dev questions..."
    & $Py (Join-Path $Src "demo\build\pick_threshold.py") --artifacts $Art --hf
    if ($LASTEXITCODE) { throw "pick_threshold failed" }
}

$env:LUMBR_BACKEND_KEY = "dev"
$env:LUMBR_ARTIFACTS = "$Art"
Write-Host ""
Write-Host "Lumbr search service on http://127.0.0.1:8787  (Ctrl+C to stop)"
Write-Host "In another terminal:  .venv\Scripts\python ask.py `"your question`""
& $Py -m uvicorn app.main:app --app-dir (Join-Path $Src "demo\backend") --host 127.0.0.1 --port 8787
