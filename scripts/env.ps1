# Dot-source this file in each PowerShell session:  . .\scripts\env.ps1
# Keeps the HF cache inside the repo and activates the venv.
# Optional: a CA bundle at .certs\ca-bundle.pem is used for HTTPS if present (for intercepting proxies).
$root = Split-Path -Parent $PSScriptRoot
$env:HF_HOME = Join-Path $root '.hf'
$caBundle = Join-Path $root '.certs\ca-bundle.pem'
if (Test-Path $caBundle) {
    $env:SSL_CERT_FILE = $caBundle
    $env:REQUESTS_CA_BUNDLE = $caBundle
    $env:PIP_CERT = $caBundle
}
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:GRADIO_SSR_MODE = 'false'
$env:PYTHONUTF8 = '1'
& (Join-Path $root '.venv\Scripts\Activate.ps1')
Write-Host "HF_HOME=$env:HF_HOME"
