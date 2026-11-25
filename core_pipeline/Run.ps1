param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PipelineArgs)
$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run Install.ps1 first, or call run.py with a configured Python 3.12 environment.' }
if (-not $PipelineArgs) { $PipelineArgs = @('doctor') }
& $python (Join-Path $PSScriptRoot 'run.py') @PipelineArgs
exit $LASTEXITCODE
