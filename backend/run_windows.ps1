# Start the CV backend on your Windows PC and expose it through ngrok.
# One-time setup:
#   py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1 ; pip install -r requirements.txt
#   Install ngrok, run `ngrok config add-authtoken <token>`, and note your free dev domain.
#   Copy .env.example to .env and set CV_API_KEY.
# Usage (from the repository root):  .\backend\run_windows.ps1 -Domain your-name.ngrok-free.app

param([Parameter(Mandatory = $true)][string]$Domain)

Get-Content .env | Where-Object { $_ -match '^\s*[^#].*=' } | ForEach-Object {
    $name, $value = $_ -split '=', 2
    Set-Item -Path "Env:$($name.Trim())" -Value $value.Trim()
}

.\.venv\Scripts\Activate.ps1
Start-Process -NoNewWindow ngrok -ArgumentList "http", "--url=$Domain", "8000"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
