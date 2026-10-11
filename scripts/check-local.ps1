# Run the same checks as CI. Usage: scripts\check-local.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$python = if (Test-Path .venv\Scripts\python.exe) { ".venv\Scripts\python.exe" } else { "python" }

& $python -m ruff check .
if ($LASTEXITCODE) { exit 1 }
& $python -m ruff format --check .
if ($LASTEXITCODE) { exit 1 }
& $python -m pytest -q
if ($LASTEXITCODE) { exit 1 }

Write-Host "All local checks passed." -ForegroundColor Green
