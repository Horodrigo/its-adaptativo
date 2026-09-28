param(
	[switch]$Build
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Set-Location -Path $PSScriptRoot

if ($Build) {
	docker compose up -d --build
}
else {
	docker compose up -d
}

Start-Sleep -Seconds 2
Start-Process "http://localhost:8501"

if ($Build) {
	Write-Host "Stack iniciada com rebuild. Chat: http://localhost:8501 | API: http://localhost:8000/docs" -ForegroundColor Green
}
else {
	Write-Host "Stack iniciada (sem rebuild). Chat: http://localhost:8501 | API: http://localhost:8000/docs" -ForegroundColor Green
}
