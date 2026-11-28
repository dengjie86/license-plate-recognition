# Bootstrap the Windows x64 CPU demo in a project-local environment.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root '.local\demo'
$uvVersion = '0.13.10'
$uv = Join-Path $runtime "uv-$uvVersion.exe"
$venv = Join-Path $runtime 'venv'
$python = Join-Path $venv 'Scripts\python.exe'

$demoArgs = $args
if ($args.Count -eq 0) {
    Add-Type -AssemblyName System.Windows.Forms
    $picker = New-Object System.Windows.Forms.OpenFileDialog
    try {
        $picker.Title = '选择要识别的车辆照片'
        $picker.Filter = '车辆图片 (*.jpg;*.jpeg;*.png;*.bmp;*.webp)|*.jpg;*.jpeg;*.png;*.bmp;*.webp'
        $picker.InitialDirectory = Join-Path $root 'examples'
        $picker.RestoreDirectory = $true
        if ($picker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK) { exit 0 }
        $demoArgs = @($picker.FileName)
    } finally {
        $picker.Dispose()
    }
}

if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) {
    Write-Host 'Downloading the Windows environment manager...'
    [IO.Directory]::CreateDirectory($runtime) | Out-Null
    $temp = Join-Path $runtime ([guid]::NewGuid().ToString('N'))
    $zip = "$temp.zip"
    $exe = "$temp.exe"
    try {
        $ProgressPreference = 'SilentlyContinue'
        $url = "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        $expected = '297b3881fe1adfb922becc2c1613202abb41dc83ea5ff43d472aa087ca1f8683'
        $hasher = [Security.Cryptography.SHA256]::Create()
        try {
            $digest = [BitConverter]::ToString($hasher.ComputeHash([IO.File]::ReadAllBytes($zip))).Replace('-', '')
        } finally {
            $hasher.Dispose()
        }
        if ($digest -ne $expected) {
            throw 'The downloaded uv archive failed its SHA-256 check. Run the launcher again.'
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('uv.exe'), $exe)
        } finally {
            $archive.Dispose()
        }
        try {
            [IO.File]::Move($exe, $uv)
        } catch [IO.IOException] {
            if (-not (Test-Path -LiteralPath $uv -PathType Leaf)) { throw }
        }
    } finally {
        [IO.File]::Delete($zip)
        [IO.File]::Delete($exe)
    }
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtime 'python'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_PYTHON_INSTALL_BIN = '0'
$env:UV_CACHE_DIR = Join-Path $runtime 'cache'
$pythonVersion = '3.11.15'
$envReady = $false
if (Test-Path -LiteralPath $python -PathType Leaf) {
    # A copied Windows venv may still start using the original project's Python.
    $probe = @'
import sys
from pathlib import Path
venv, runtimes = (Path(arg).resolve() for arg in sys.argv[1:3])
valid = (Path(sys.prefix).resolve() == venv and
         Path(sys.base_prefix).resolve().parent == runtimes and
         sys.version.split()[0] == sys.argv[3])
sys.exit(0 if valid else 1)
'@
    $envReady = & {
        $ErrorActionPreference = 'Continue'
        & $python -I -B -c $probe $venv $env:UV_PYTHON_INSTALL_DIR $pythonVersion 2>$null
        $LASTEXITCODE -eq 0
    }
}
if (-not $envReady) {
    Write-Host '正在为当前项目路径准备 Python 运行环境...'
    & $uv venv --managed-python --python $pythonVersion --allow-existing $venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

Write-Host 'Checking CPU dependencies...'
& $uv pip install --python $python --torch-backend cpu -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python (Join-Path $root 'demo.py') @demoArgs
$status = $LASTEXITCODE
if ($args.Count -eq 0 -and $status -eq 0 -and -not [Console]::IsInputRedirected) {
    [void](Read-Host '按 Enter 键结束')
}
exit $status
