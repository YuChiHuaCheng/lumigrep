# LumiGrep one-line installer for Windows (x64)
# Usage (PowerShell):
#   irm https://raw.githubusercontent.com/YuChiHuaCheng/lumigrep/main/install.ps1 | iex
# Optional environment variables:
#   $env:LUMIGREP_PACK = "pro"   # "pro" (default, 240 MB), "lite" (90 MB), or "none"
#   $env:LUMIGREP_MIRROR = "https://gh-proxy.com"

$ErrorActionPreference = "Stop"

$Repo = "YuChiHuaCheng/lumigrep"
$Version = if ($env:LUMIGREP_VERSION) { $env:LUMIGREP_VERSION } else { "v0.1.0" }
$Pack = if ($env:LUMIGREP_PACK) { $env:LUMIGREP_PACK } else { "pro" }
$Mirror = if ($env:LUMIGREP_MIRROR) { $env:LUMIGREP_MIRROR.TrimEnd("/") } else { "" }
$InstallDir = if ($env:LUMIGREP_INSTALL_DIR) { $env:LUMIGREP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "lumigrep\bin" }

$Asset = "lumigrep-windows-x64.zip"
$RawUrl = "https://github.com/$Repo/releases/download/$Version/$Asset"
$Url = if ($Mirror) { "$Mirror/$RawUrl" } else { $RawUrl }

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("lumigrep-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Asset
    Write-Host "Installing LumiGrep $Version ($Asset) ..."
    Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force

    Copy-Item (Join-Path $TmpDir "lumigrep.exe") (Join-Path $InstallDir "lumigrep.exe") -Force
    Get-ChildItem -Path $TmpDir -Filter "*.dll" | ForEach-Object {
        Copy-Item $_.FullName (Join-Path $InstallDir $_.Name) -Force
    }

    # Add InstallDir to current user PATH if missing
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $Parts = $UserPath.Split(";", [System.StringSplitOptions]::RemoveEmptyEntries)
    if ($Parts -notcontains $InstallDir) {
        $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$InstallDir;$env:Path"
        Write-Host "Added $InstallDir to your User PATH (reopen terminal if needed)."
    }

    $BinPath = Join-Path $InstallDir "lumigrep.exe"
    Write-Host "Installed binary -> $BinPath"

    if ($Pack -ne "none") {
        Write-Host ""
        Write-Host "Downloading offline model pack '$Pack' (set `$env:LUMIGREP_PACK='lite' for 90 MB, or 'none' to skip) ..."
        if ($Mirror) {
            & $BinPath models download --pack $Pack --mirror $Mirror
        } else {
            & $BinPath models download --pack $Pack
        }
    }

    Write-Host ""
    Write-Host "Done! Try searching a photo folder:"
    Write-Host '  lumigrep "交换戒指特写" --dir .\photos --top 6'
}
finally {
    Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
