# TASK-59 runs: starts the desktop's dashboard (rank 0) on loopback, with node port 47390.
# Usage: dash59.ps1 -Folder E:\shares59\b1 [-Copy]   (-Copy hard-links E:\models\olmoe's file in, for a share from the dashboard)
# The token and node secret stay in %TEMP%\dash55, as in TASK-55, so the agents' secrets still match.
param([string]$Folder, [switch]$Copy, [int]$CapMb = 2000,[string]$Exe = "$env:TEMP\tf59-base\bin\tfswarm.exe")
$secrets = "$env:TEMP\dash55"
$model = "olmoe-1b-7b-0924-instruct-q8_0.gguf"
Get-Process tfswarm -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 1
New-Item -ItemType Directory -Force "$Folder\models", "$Folder\logs" | Out-Null
if ($Copy)
{
    foreach ($f in @($model, "$model.tfsum"))
    {
        if (-not (Test-Path "$Folder\models\$f"))
        {
            New-Item -ItemType HardLink -Path "$Folder\models\$f" -Target "E:\models\olmoe\$f" | Out-Null
        }
    }
}
# Caps of 2,000 MB on every machine spread the 7.36 GB file over all four ranks.
$caps = (@("", "n1", "n2", "wsl") | ForEach-Object { "{`"node`":`"$_`",`"vram_mb`":$CapMb,`"disk_mb`":$CapMb}" }) -join ","
# A Windows node on the desktop, "win", takes twice as much, so a rebalance onto it and wsl fits.
$caps += ",{`"node`":`"win`",`"vram_mb`":$(2 * $CapMb),`"disk_mb`":$(2 * $CapMb)}"
$json = "{`"role`":`"dashboard`",`"dashboard`":{`"models`":`"$($Folder.Replace('\', '\\'))\\models`",`"port`":8099,`"node_port`":47390,`"router_port`":18099,`"expert_port`":47470,`"placement`":{`"policy`":`"tiered`",`"cache_slots`":64,`"caps`":[$caps]}}}"
[System.IO.File]::WriteAllText("$Folder\settings.json", $json)
$argv = @("dashboard", "--settings", "$Folder\settings.json", "--models", "$Folder\models", "--listen", "127.0.0.1:8099", "--node-port", "47390",
    "--token-file", "$secrets\dashboard.token", "--node-secret-file", "$secrets\node.secret",
    "--nodes-file", "$Folder\dashboard.nodes", "--log-dir", "$Folder\logs")
Start-Process -FilePath $Exe -ArgumentList $argv -RedirectStandardError "$Folder\dashboard.log" -RedirectStandardOutput "$Folder\dashboard.out" -WindowStyle Hidden
Start-Sleep 3
Get-Content "$Folder\dashboard.log"
