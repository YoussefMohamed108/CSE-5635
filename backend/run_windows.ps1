# Start the CV backend on your Windows PC and expose it to the website.
#
# Default: a Cloudflare named tunnel that serves https://api.pc-ex.store (see docs/BACKEND.md).
# Fallback: ngrok, if Cloudflare is not set up yet.
#
# One-time setup (from the repository root):
#   py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -r requirements.txt
#   Copy .env.example to .env and set CV_API_KEY.
#   Cloudflare: follow docs/BACKEND.md once (login, create the tunnel, route api.pc-ex.store).
#
# Usage:
#   .\backend\run_windows.ps1                          # Cloudflare tunnel "cv-backend"
#   .\backend\run_windows.ps1 -Tunnel other-name       # a tunnel with another name
#   .\backend\run_windows.ps1 -Ngrok your-name.ngrok-free.app   # ngrok fallback
param(
    [string]$Tunnel = "cv-backend",
    [string]$Ngrok = ""
)
$ErrorActionPreference = "Stop"

# Load .env into this PowerShell session so uvicorn sees CV_API_KEY.
Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object {
    $name, $value = $_ -split '=', 2
    Set-Item -Path "Env:$($name.Trim())" -Value $value.Trim()
}
.\.venv\Scripts\Activate.ps1

# Start the tunnel in the background; it forwards public HTTPS traffic to 127.0.0.1:8000.
if ($Ngrok) {
    Write-Host "Starting ngrok on https://$Ngrok"
    $tunnelProc = Start-Process -PassThru -NoNewWindow ngrok -ArgumentList "http", "--url=$Ngrok", "8000"
} else {
    Write-Host "Starting Cloudflare tunnel '$Tunnel' (ingress rules in ~\.cloudflared\config.yml)"
    $tunnelProc = Start-Process -PassThru -NoNewWindow cloudflared -ArgumentList "tunnel", "run", $Tunnel
}

try {
    # The backend only listens on localhost; the tunnel is the only way in from outside.
    uvicorn backend.main:app --host 127.0.0.1 --port 8000
} finally {
    # Stop the tunnel when you press Ctrl+C in this window.
    if ($tunnelProc -and -not $tunnelProc.HasExited) { Stop-Process -Id $tunnelProc.Id }
}
