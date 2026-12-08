# Native Windows 11 x86_64 build of the engine (tfswarm.exe, TASK-40), its tray
# launcher (tfswarm-operator.exe, TASK-44) and its PoC programs (dispatch.exe, tfswarm-poc.exe). Runs in Windows PowerShell 5.1
# or PowerShell 7, no admin.
#
#   .\build.ps1             build, run the unit tests, run the PoC checks
#   .\build.ps1 -SkipChecks build and unit-test only
#   .\build.ps1 -Package    also zip bin\ for GitHub Releases into dist\
#   .\build.ps1 -Installer  also build dist\TFSwarm-Setup-VERSION.exe (TASK-45) with a CPU and a
#                           CUDA engine; needs Inno Setup 6 or 7, and what -Gpu needs.
#                           -AppVersion 1.2.3 names the release (default: git describe)
#   .\build.ps1 -Model M.gguf -Golden G.tfref   also run tfswarm's golden check, local and shm
#   .\build.ps1 -Gpu        build tfswarm.exe with CUDA (needs the CUDA toolkit and Visual Studio
#                           2022's C++ tools, whose cl.exe nvcc uses; installs either with winget
#                           if missing) and check its kernels
#
# Uses Zig from PATH if it matches .zig-version, else ~\tools\zig, and
# installs it there (tools\setup\install-zig.ps1, SHA-256 checked) if missing.
#
# Windows covers the PoC check (the two-process MoE over shared memory and
# TCP) and tfswarm's local, shm, expert and router modes on the CPU. io_uring, CUDA, and RDMA steps
# (io-test, gate) are Linux only.
param(
    [switch]$SkipChecks,
    [switch]$Gpu,
    [switch]$Package,
    [switch]$Installer,
    [string]$AppVersion,
    [string]$Model,
    [string]$Golden,
    [ValidateSet('Debug', 'ReleaseSafe', 'ReleaseFast', 'ReleaseSmall')]
    [string]$Optimize = 'ReleaseFast',
    [int]$Port = 7470
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$version = (Get-Content .zig-version -Raw).Trim()

function Find-Zig {
    $onPath = Get-Command zig -ErrorAction SilentlyContinue
    if ($onPath -and ((& $onPath.Source version) -eq $version)) { return $onPath.Source }
    $local = Join-Path $HOME 'tools\zig\zig.exe'
    if ((Test-Path $local) -and ((& $local version) -eq $version)) { return $local }
    Write-Host "Zig $version not found; installing it into ~\tools\zig"
    # The installer prints `zig version`; sent to the pipeline it would join this function's return value.
    & (Join-Path $PSScriptRoot 'tools\setup\install-zig.ps1') | Out-Host
    if (-not (Test-Path $local))
    {
        throw "Installing Zig $version failed ($local not found)"
    }
    return $local
}

# The CUDA toolkit for -Gpu: CUDA_PATH, else the checked version's default folder, else installs it with winget.
$cudaVersion = '13.1'
function Find-Cuda
{
    $roots = @($env:CUDA_PATH, [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine'),
        "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v$cudaVersion")
    foreach ($root in $roots)
    {
        if ($root -and (Test-Path (Join-Path $root 'bin\nvcc.exe')))
        {
            return $root
        }
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue))
    {
        throw "-Gpu needs the CUDA toolkit $cudaVersion (https://developer.nvidia.com/cuda-downloads); winget was not found to install it"
    }
    Write-Host "CUDA toolkit not found; installing CUDA $cudaVersion with winget (it asks for admin)"
    # Run on this console, not through the pipeline, so winget's license prompt works.
    $wingetArgs = @('install', '--id', 'Nvidia.CUDA', '--version', $cudaVersion, '--exact', '--source', 'winget')
    $p = Start-Process winget -ArgumentList $wingetArgs -NoNewWindow -Wait -PassThru
    # The installer sets CUDA_PATH for new processes only, so read it back from the registry.
    $root = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if (-not ($root -and (Test-Path (Join-Path $root 'bin\nvcc.exe'))))
    {
        throw "Installing CUDA $cudaVersion failed (winget exit $($p.ExitCode), nvcc.exe not found)"
    }
    return $root
}

# The newest MSVC host compiler nvcc accepts (CUDA 13.1 takes MSVC up to 19.49, toolset 14.4x).
function Search-ClDir
{
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere))
    {
        return $null
    }
    $cls = & $vswhere -all -products * -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\cl.exe' |
        Where-Object { $_ -match '\\MSVC\\14\.(\d+)\.' -and [int]$Matches[1] -lt 50 } |
        Sort-Object { [version](($_ -split '\\MSVC\\')[1] -split '\\')[0] } -Descending
    if (-not $cls)
    {
        return $null
    }
    return Split-Path @($cls)[0]
}

# Finds that compiler, installing Visual Studio 2022 Build Tools with its C++ workload if it is missing.
function Find-ClDir
{
    $dir = Search-ClDir
    if ($dir)
    {
        return $dir
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue))
    {
        throw "-Gpu needs MSVC 14.4x (Visual Studio 2022's C++ tools) for nvcc; winget was not found to install it"
    }
    Write-Host "MSVC 14.4x not found; installing Visual Studio 2022 Build Tools with the C++ workload (several GB, asks for admin)"
    $vsArgs = '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
    # Run on this console, not through the pipeline, so winget's prompts work.
    $wingetArgs = @('install', '--id', 'Microsoft.VisualStudio.2022.BuildTools', '--exact', '--source', 'winget', '--override', "`"$vsArgs`"")
    $p = Start-Process winget -ArgumentList $wingetArgs -NoNewWindow -Wait -PassThru
    $dir = Search-ClDir
    if (-not $dir)
    {
        throw "Installing Visual Studio 2022 Build Tools failed (winget exit $($p.ExitCode), cl.exe 14.4x not found); if it was already installed, add 'Desktop development with C++' in the Visual Studio Installer"
    }
    return $dir
}

# Loads the C++ environment for the toolset holding cl.exe in $ClDir into this process.
# Otherwise nvcc runs that install's vcvars64.bat, which picks its default toolset, so Visual Studio 2026 pairs its 14.5x headers with a 14.4x cl.exe.
function Enter-MsvcEnv([string]$ClDir)
{
    $parts = $ClDir -split '\\VC\\Tools\\MSVC\\'
    # Each load lengthens this window's PATH, and after a few vcvarsall.bat fails.
    if ("$env:VCToolsInstallDir".TrimEnd([char]92) -eq ($ClDir -split '.bin.Hostx64.')[0] -and $env:VSCMD_ARG_TGT_ARCH -eq 'x64')
    {
        Write-Host "MSVC: toolset $env:VCToolsVersion, already loaded"
        return
    }
    $vcvars = Join-Path $parts[0] 'VC\Auxiliary\Build\vcvarsall.bat'
    $toolset = ((($parts[1] -split '\\')[0]) -split '\.')[0..1] -join '.'
    $lines = cmd /c "`"$vcvars`" x64 -vcvars_ver=$toolset >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0)
    {
        throw "vcvarsall.bat x64 -vcvars_ver=$toolset failed (exit $LASTEXITCODE)"
    }
    foreach ($line in $lines)
    {
        if ($line -match '^([^=]+)=(.*)$')
        {
            Set-Item "env:$($Matches[1])" $Matches[2]
        }
    }
    Write-Host "MSVC: toolset $env:VCToolsVersion from $($parts[0])"
}

# Inno Setup's compiler, installed for this user or for everyone.
function Search-Iscc
{
    $onPath = Get-Command iscc -ErrorAction SilentlyContinue
    if ($onPath)
    {
        return $onPath.Source
    }
    foreach ($dir in "$env:LOCALAPPDATA\Programs\Inno Setup 7", "$env:LOCALAPPDATA\Programs\Inno Setup 6", "$env:ProgramFiles\Inno Setup 7", "${env:ProgramFiles(x86)}\Inno Setup 6")
    {
        $exe = Join-Path $dir 'ISCC.exe'
        if (Test-Path $exe)
        {
            return $exe
        }
    }
    return $null
}

# Finds Inno Setup's compiler, installing Inno Setup 7 with winget if it is missing.
function Find-Iscc
{
    $exe = Search-Iscc
    if ($exe)
    {
        return $exe
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue))
    {
        throw "-Installer needs Inno Setup 7 (https://jrsoftware.org/isdl.php); winget was not found to install it"
    }
    Write-Host "Inno Setup not found; installing Inno Setup 7 with winget"
    # Run on this console, not through the pipeline, so winget's prompts work.
    $wingetArgs = @('install', '--id', 'JRSoftware.InnoSetup.7', '--exact', '--source', 'winget')
    $p = Start-Process winget -ArgumentList $wingetArgs -NoNewWindow -Wait -PassThru
    $exe = Search-Iscc
    if (-not $exe)
    {
        throw "Installing Inno Setup 7 failed (winget exit $($p.ExitCode), ISCC.exe not found)"
    }
    return $exe
}

# Native commands write progress to stderr, so only the exit code means failure.
function Invoke-Step([string]$Name, [scriptblock]$Command) {
    Write-Host ""
    Write-Host "== $Name" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE)" }
}

# Starts the TCP expert, runs the router against it, and requires both to exit 0.
function Invoke-TcpCheck([string]$Name, [string[]]$Extra) {
    Write-Host ""
    Write-Host "== $Name" -ForegroundColor Cyan
    $expertArgs = @('expert', '--port', "$Port") + $Extra
    $expert = Start-Process $dispatch -ArgumentList $expertArgs -NoNewWindow -PassThru
    $null = $expert.Handle  # without this, ExitCode stays empty after exit
    & $dispatch router --host 127.0.0.1 --port $Port @Extra
    $routerExit = $LASTEXITCODE
    if (-not $expert.WaitForExit(15000)) { $expert.Kill(); throw "$Name failed: expert did not exit" }
    if ($routerExit -ne 0 -or $expert.ExitCode -ne 0) {
        throw "$Name failed (router exit $routerExit, expert exit $($expert.ExitCode))"
    }
}

$zig = Find-Zig
Write-Host "Zig: $zig"

# Release binaries target x86_64_v2 (SSE4.2 CRC32C), like the Linux x86_64 build.
$buildArgs = @('-Dtarget=x86_64-windows-gnu', '-Dcpu=x86_64_v2', "-Doptimize=$Optimize")
$gpuFlag = @()
if ($Gpu) {
    $clDir = Find-ClDir
    Enter-MsvcEnv $clDir
    $buildArgs += @('-Dgpu=true', "-Dccbin=$clDir", "-Dcuda=$(Find-Cuda)")
    $gpuFlag = @('--gpu')
}
Invoke-Step 'Unit tests' { & $zig build test --summary all }
Invoke-Step "Build ($Optimize)" { & $zig build install tfswarm @buildArgs }
$dispatch = Join-Path $PSScriptRoot 'zig-out\bin\dispatch.exe'
$tfswarm = Join-Path $PSScriptRoot 'zig-out\bin\tfswarm.exe'

if (-not $SkipChecks) {
    Invoke-Step 'Dispatch check, shared memory (4,096 + 4,096 packets)' { & $dispatch shm }
    Invoke-Step 'PoC check: two-process MoE vs PyTorch goldens, shared memory' { & $dispatch shm --moe }
    Invoke-TcpCheck 'Dispatch check, TCP loopback' @()
    Invoke-TcpCheck 'PoC check: two-process MoE vs PyTorch goldens, TCP loopback' @('--moe')
    if ($Model -and $Golden) {
        Invoke-Step 'tfswarm local: one process vs the transformers golden' { & $tfswarm local $Model --golden $Golden @gpuFlag }
        Invoke-Step 'tfswarm shm: two processes vs the same golden' { & $tfswarm shm $Model --golden $Golden --payload f32 @gpuFlag }
    }
    if ($Gpu) {
        Invoke-Step 'GPU kernels for every weight format vs the CPU' { & $tfswarm gpu-formats }
    }
}

if ($Package) {
    $tag = (git describe --tags 2>$null)
    if (-not $tag) { $tag = 'dev' }
    $name = "tensorfold-swarm-$tag-windows-x86_64"
    $stage = Join-Path $PSScriptRoot "dist\$name"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory -Force (Join-Path $stage 'bin') | Out-Null
    Copy-Item zig-out\bin\*.exe (Join-Path $stage 'bin')
    Copy-Item README.md, POC.md, LICENSE, THIRD_PARTY.md $stage
    Copy-Item csrc/python/LICENSE (Join-Path $stage PYTHON-LICENSE.txt)
    $zip = "$stage.zip"
    if (Test-Path $zip) { Remove-Item -Force $zip }
    Compress-Archive -Path $stage -DestinationPath $zip
    $hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
    "$hash  $name.zip" | Set-Content -Encoding ascii "$zip.sha256"
    Write-Host ""
    Write-Host "Packaged $zip"
    Write-Host "SHA-256  $hash"
}

if ($Installer) {
    $iscc = Find-Iscc
    $ver = if ($AppVersion) { $AppVersion } else { (git describe --tags --match 'v[0-9]*') }
    $ver = "$ver".Trim() -replace '^v', ''
    $num = if ($ver -match '^(\d+)\.(\d+)\.(\d+)') { "$($Matches[1]).$($Matches[2]).$($Matches[3]).0" } else { '0.0.0.0' }
    $common = @('-Dtarget=x86_64-windows-gnu', '-Dcpu=x86_64_v2', "-Doptimize=$Optimize", "-Dversion=$ver")
    $clDir = Find-ClDir
    Enter-MsvcEnv $clDir
    $cudaRoot = Find-Cuda
    Invoke-Step "Installer: CPU engine $ver" { & $zig build tfswarm @common --prefix zig-out\cpu }
    Invoke-Step "Installer: CUDA engine $ver" { & $zig build tfswarm @common '-Dgpu=true' "-Dccbin=$clDir" "-Dcuda=$cudaRoot" --prefix zig-out\cuda }
    Invoke-Step 'Installer: Inno Setup' {
        & $iscc /Qp "/DAppVersion=$ver" "/DNumericVersion=$num" "/DCpuBin=$PSScriptRoot\zig-out\cpu\bin" "/DCudaBin=$PSScriptRoot\zig-out\cuda\bin" installer\tfswarm.iss
    }
    $setup = Join-Path $PSScriptRoot "dist\TFSwarm-Setup-$ver.exe"
    Write-Host ""
    Write-Host "Installer $setup"
    Write-Host "SHA-256  $((Get-FileHash $setup -Algorithm SHA256).Hash.ToLower())"
}

Write-Host ""
Write-Host "Done. Binaries are in zig-out\bin." -ForegroundColor Green
