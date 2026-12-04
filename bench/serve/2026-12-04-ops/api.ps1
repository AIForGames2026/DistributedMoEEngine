# Calls the loopback test dashboard's API with the admin token. Usage: api.ps1 -Folder E:\ops\a -Path /api/state [-Body '{...}']
param([string]$Folder, [string]$Path, [string]$Body, [int]$Port = 8199)
$token = (Get-Content "$env:TEMP\ops-$(Split-Path $Folder -Leaf)\dashboard.token" -Raw).Trim()
$h = @{ Authorization = "Bearer $token" }
if ($Body)
{
    Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$Port$Path" -Headers $h -ContentType "application/json" -Body $Body -TimeoutSec 30
}
else
{
    Invoke-RestMethod -Uri "http://127.0.0.1:$Port$Path" -Headers $h -TimeoutSec 30
}
