# Convenience launcher for the craft packet capture (see scripts/capture-craft.mjs).
# Opens BDS in its own window so you can type console commands (op / give), waits
# for it to bind, then runs the capture relay in THIS window. Ctrl+C the relay
# when you have finished crafting; captures land in data/capture/.
#
#   powershell.exe scripts\capture-session.ps1
#
# Prereq (once, admin PowerShell) so your Minecraft client can reach localhost:
#   CheckNetIsolation LoopbackExempt -a -n="Microsoft.MinecraftUWP_8wekyb3d8bbwe"

param(
  [string]$BdsDir = "C:\Users\chase\Downloads\bedrock-server-1.26.21.1",
  [int]$RelayPort = 19130,
  [int]$BdsPort = 19132
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$exe = Join-Path $BdsDir "bedrock_server.exe"
if (-not (Test-Path $exe)) { throw "BDS not found at $exe (pass -BdsDir <path>)" }

# Don't start a second BDS if one is already up.
if (-not (Get-NetUDPEndpoint -LocalPort $BdsPort -ErrorAction SilentlyContinue)) {
  Write-Host "Starting BDS in a new window: $exe" -ForegroundColor Cyan
  Start-Process -FilePath $exe -WorkingDirectory $BdsDir
} else {
  Write-Host "BDS already listening on $BdsPort - reusing it." -ForegroundColor Yellow
}

Write-Host "Waiting for BDS on UDP $BdsPort ..." -ForegroundColor Cyan
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
  if (Get-NetUDPEndpoint -LocalPort $BdsPort -ErrorAction SilentlyContinue) { break }
  Start-Sleep -Milliseconds 1000
}
if (-not (Get-NetUDPEndpoint -LocalPort $BdsPort -ErrorAction SilentlyContinue)) {
  throw "BDS never bound $BdsPort - check its window for errors."
}

Write-Host ""
Write-Host "BDS is up. In the BDS window, run:    op <yourGamertag>" -ForegroundColor Yellow
Write-Host "Then connect your client to 127.0.0.1:$RelayPort and, IN SURVIVAL, run in chat:" -ForegroundColor Yellow
Write-Host "    /gamerule keepInventory true" -ForegroundColor Yellow
Write-Host "    /give @s oak_log 16" -ForegroundColor Yellow
Write-Host "Then craft oak_planks (recipe book AND by hand), and a wooden_pickaxe at a table." -ForegroundColor Yellow
Write-Host "Ctrl+C this window when done. Capture: data\capture\craft-capture-*.jsonl" -ForegroundColor Yellow
Write-Host ""
Write-Host "Starting capture relay ($RelayPort -> $BdsPort)..." -ForegroundColor Cyan

$env:CAPTURE_LISTEN_PORT = "$RelayPort"
$env:CAPTURE_BDS_PORT = "$BdsPort"
node scripts/capture-craft.mjs
