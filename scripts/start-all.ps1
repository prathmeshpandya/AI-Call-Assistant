# Starts everything (LLM server, backend, frontend), each in its own window, then opens the browser.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\start-all.ps1
# To stop: close the three windows.
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Wait-Url([string]$Url, [string]$Name, [int]$Seconds) {
    Write-Host "Waiting for $Name ..."
    for ($i = 0; $i -lt $Seconds; $i++) {
        try { Invoke-WebRequest $Url -UseBasicParsing -TimeoutSec 3 | Out-Null; Write-Host "$Name is ready."; return } catch { Start-Sleep 1 }
    }
    throw "$Name did not start within $Seconds s. Look at its window for the error."
}

function Start-Window([string]$Dir, [string]$Command) {
    Start-Process powershell -WorkingDirectory $Dir -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $Command
}

Start-Window $root "& '.\scripts\start-llm.ps1'"
Wait-Url "http://127.0.0.1:8080/health" "LLM server" 120
Start-Window (Join-Path $root "backend") "& '.\.venv\Scripts\python.exe' -m app.main"
Wait-Url "http://127.0.0.1:8000/api/health" "Backend" 90
Start-Window (Join-Path $root "frontend") "npm run dev"
Wait-Url "http://localhost:5173" "Frontend" 60
Start-Process "http://localhost:5173"
