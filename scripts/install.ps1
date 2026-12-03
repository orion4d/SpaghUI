[CmdletBinding()]
param(
    [ValidateSet("auto", "cuda", "cpu")][string]$Mode = "auto",
    [string]$Python = "",
    [switch]$TensorRT
)
$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot
$environmentPath = Join-Path $project ".venv"
$environmentPython = Join-Path $environmentPath "Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

function Invoke-Python([string]$Executable, [string[]]$PythonArguments) {
    & $Executable @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE): $($PythonArguments[0])" }
}
function Find-Python {
    if ($Python) {
        $command = Get-Command $Python -ErrorAction Stop
        return $command.Source
    }
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        foreach ($version in @("-3.13")) {
            $candidate = & $launcher.Source $version -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $candidate) { return [string]($candidate | Select-Object -Last 1) }
        }
    }
    foreach ($name in @("python.exe", "python3.exe")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command -and $command.Source -notlike "*\WindowsApps\*") { return $command.Source }
    }
    throw "Install Python 3.13 x64 from https://www.python.org/downloads/windows/ and run this installer again."
}

try {
    Write-Host ("SpaghUI " + (Get-Content -LiteralPath (Join-Path $project "VERSION") -Raw).Trim() + " - isolated .venv installation") -ForegroundColor Cyan
    Write-Host "Project: $project"
    if (-not (Test-Path -LiteralPath $environmentPython)) {
        if (Test-Path -LiteralPath $environmentPath) {
            throw ".venv exists but has no working Python. Move it aside before retrying; no files were deleted."
        }
        $bootstrap = Find-Python
        Invoke-Python $bootstrap @("-c", "import sys,struct; assert sys.version_info[:2]==(3,13) and struct.calcsize('P')==8, 'Use Python 3.13 x64 for this Windows release.'")
        Invoke-Python $bootstrap @("-m", "venv", $environmentPath)
    }
    Invoke-Python $environmentPython @("-c", "import sys; assert sys.prefix != sys.base_prefix and sys.version_info[:2]==(3,13), 'An isolated Python 3.13 virtual environment is required.'")
    Invoke-Python $environmentPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
    if ($Mode -eq "auto") {
        $gpu = $false
        $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
        if ($smi) {
            & $smi.Source --query-gpu=name --format=csv,noheader 2>$null | Out-Host
            $gpu = ($LASTEXITCODE -eq 0)
        }
        $Mode = if ($gpu) { "cuda" } else { "cpu" }
    }
    $dependencyArguments = @("-X", "utf8", "-B", (Join-Path $PSScriptRoot "update_dependencies.py"), "--mode", $Mode)
    if ($TensorRT) { $dependencyArguments += "--tensorrt" }
    Invoke-Python $environmentPython $dependencyArguments
    foreach ($folder in @("models\diffusion_models", "models\text_encoders", "models\clip", "models\vae",
                         "models\loras", "models\upscale_models", "models\birefnet", "data", "cache")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $project $folder) | Out-Null
    }
    Invoke-Python $environmentPython @("-m", "pip", "check")
    $checkArguments = @("-X", "utf8", "-B", (Join-Path $PSScriptRoot "check_install.py"), "--mode", $Mode)
    if ($Mode -eq "cuda") { $checkArguments += "--require-cuda" }
    Invoke-Python $environmentPython $checkArguments
    Write-Host ""
    Write-Host "Installation complete. Run lancer_windows.bat." -ForegroundColor Green
    Write-Host "Model weights are not included. See docs/MODELS.md."
    exit 0
} catch {
    Write-Host ""
    Write-Host "Installation stopped: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "See INSTALLATION.md. The existing venv and personal files were not removed."
    exit 1
}
