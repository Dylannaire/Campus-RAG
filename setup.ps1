param([switch]$Lite)
. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
if (-not (Test-Path '.\venv\Scripts\python.exe')) {
    python -m venv venv
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}
$PythonExe = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
& $PythonExe -m ensurepip --upgrade --default-pip
if ($LASTEXITCODE -ne 0) { throw 'pip bootstrap failed' }
& $PythonExe -m pip install --upgrade pip --no-cache-dir --no-compile
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
if ($Lite) {
    & $PythonExe -m pip install -r requirements-lite.txt --no-cache-dir --no-compile
    if ($LASTEXITCODE -ne 0) { throw 'Lite dependency installation failed' }
    return
}
# Install the CPU wheel first; avoid downloading NVIDIA/CUDA dependencies.
$TorchRequirement = 'torch>=2.8,<3'
$DependencyFile = 'requirements.txt'
if (Test-Path 'requirements.lock.txt') {
    $DependencyFile = 'requirements.lock.txt'
    $LockedTorch = Get-Content 'requirements.lock.txt' | Where-Object { $_ -match '^torch==' } | Select-Object -First 1
    if ($LockedTorch) { $TorchRequirement = $LockedTorch }
}
& $PythonExe -m pip install $TorchRequirement --index-url https://download.pytorch.org/whl/cpu --no-cache-dir --no-compile
if ($LASTEXITCODE -ne 0) { throw 'CPU torch installation failed' }
& $PythonExe -m pip install -r $DependencyFile --no-cache-dir --no-compile
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
Write-Host 'Environment ready on E drive.'

