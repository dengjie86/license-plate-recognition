# Bootstrap the Windows x64 CPU demo in a project-local environment.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root '.local\demo'
$uvVersion = '0.13.10'
$uv = Join-Path $runtime "uv-$uvVersion.exe"
$venv = Join-Path $runtime 'venv'
$python = Join-Path $venv 'Scripts\python.exe'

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
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Host 'Preparing Python 3.11 for this project...'
    & $uv venv --managed-python --python 3.11.15 $venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

Write-Host 'Checking CPU dependencies...'
& $uv pip install --python $python --torch-backend cpu -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python (Join-Path $root 'demo.py') @args
exit $LASTEXITCODE
