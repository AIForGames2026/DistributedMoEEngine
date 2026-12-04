# Ops features on one Windows machine: a dashboard on loopback and nodes t1, t2 (logs, node view, handoff, trusted peers).
# Usage: local-ops.ps1 -Folder E:\ops\a [-Nodes t1,t2] [-PassNodes t2] [-Passphrase "..."] [-Exe zig-out\bin\tfswarm.exe] [-NodeArgs @()]
# Secrets live in %TEMP%\ops-LEAF (they must be inside the profile); the rest in the folder. Stops every tfswarm process first.
# Nodes in -PassNodes link with the cluster passphrase instead of the node secret.
param([string]$Folder, [string[]]$Nodes = @("t1", "t2"), [string[]]$PassNodes = @(), [string]$Passphrase = "",
    [string]$Exe = "zig-out\bin\tfswarm.exe", [string[]]$NodeArgs = @())
$Exe = (Resolve-Path $Exe).Path
Get-Process tfswarm -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 1
$sec = "$env:TEMP\ops-$(Split-Path $Folder -Leaf)"
New-Item -ItemType Directory -Force $sec, "$Folder\dash\models", "$Folder\dash\logs" | Out-Null
if ($Passphrase)
{
    Set-Content -Path "$sec\cluster.passphrase" -Value $Passphrase -Encoding ascii
}
$argv = @("dashboard", "--models", "$Folder\dash\models", "--listen", "127.0.0.1:8199", "--node-port", "47590",
    "--token-file", "$sec\dashboard.token", "--node-secret-file", "$sec\node.secret", "--passphrase-file", "$sec\cluster.passphrase",
    "--nodes-file", "$Folder\dash\dashboard.nodes", "--log-dir", "$Folder\dash\logs", "--router-port", "18199", "--expert-port", "47670")
Start-Process -FilePath $Exe -ArgumentList $argv -RedirectStandardError "$Folder\dash\stderr.log" -RedirectStandardOutput "$Folder\dash\stdout.log" -WindowStyle Hidden
Start-Sleep 3
$i = 0
foreach ($n in $Nodes)
{
    New-Item -ItemType Directory -Force "$Folder\$n\models", "$Folder\$n\logs" | Out-Null
    $auth = if ($PassNodes -contains $n) { @("--passphrase-file", "$sec\cluster.passphrase") } else { @("--secret-file", "$sec\node.secret") }
    $nargv = @("node", "--dashboard", "127.0.0.1:47590", "--models", "$Folder\$n\models") + $auth + @(
        "--name", $n, "--log-dir", "$Folder\$n\logs", "--peer-port", "$(47700 + 10 * $i)", "--view-port", "$(47331 + $i)") + $NodeArgs
    Start-Process -FilePath $Exe -ArgumentList $nargv -RedirectStandardError "$Folder\$n\stderr.log" -RedirectStandardOutput "$Folder\$n\stdout.log" -WindowStyle Hidden
    $i++
}
Start-Sleep 3
Get-Content "$Folder\dash\stderr.log" -Tail 6
