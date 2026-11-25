param([string]$PythonPath = "")
$ErrorActionPreference = 'Stop'
$bundlePython = Join-Path (Split-Path $PSScriptRoot -Parent) 'runtime_windows\python.exe'
if (-not $PythonPath) {
    if (Test-Path -LiteralPath $bundlePython) { $PythonPath = $bundlePython }
    else { $PythonPath = (Get-Command python -ErrorAction Stop).Source }
}
$venv = Join-Path $PSScriptRoot '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & $PythonPath -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Creating the isolated Python environment failed.' }
}
& $python -m pip install -r (Join-Path $PSScriptRoot 'requirements-lock.windows-py312.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& $python (Join-Path $PSScriptRoot 'run.py') doctor --config (Join-Path $PSScriptRoot 'config.windows.json')
exit $LASTEXITCODE
