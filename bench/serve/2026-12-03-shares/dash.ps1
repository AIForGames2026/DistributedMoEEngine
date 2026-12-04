# TASK-55 three-node run: starts the desktop's dashboard (rank 0) on loopback.
# Usage: dash.ps1 -Folder E:\shares55\hf (models and logs); the token and node secret stay in %TEMP%\dash55.
param([string]$Folder, [string]$Exe = "$env:TEMP\tf55-gpu\bin\tfswarm.exe")
$secrets = "$env:TEMP\dash55"
New-Item -ItemType Directory -Force "$Folder\models", "$Folder\logs", $secrets | Out-Null
Get-Process tfswarm -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 1
$argv = @("dashboard", "--models", "$Folder\models", "--listen", "127.0.0.1:8099", "--node-port", "47390",
    "--token-file", "$secrets\dashboard.token", "--node-secret-file", "$secrets\node.secret",
    "--nodes-file", "$Folder\dashboard.nodes", "--log-dir", "$Folder\logs")
Start-Process -FilePath $Exe -ArgumentList $argv -RedirectStandardError "$Folder\dashboard.log" -RedirectStandardOutput "$Folder\dashboard.out" -WindowStyle Hidden
Start-Sleep 3
Get-Content "$Folder\dashboard.log"
