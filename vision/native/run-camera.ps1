param(
    [int]$Camera = 0,
    [string]$InputVideo = "",
    [string]$OutputJsonl = "",
    [int]$MaxFrames = 0,
    [switch]$Headless,
    [switch]$NoExpression
)

$nativeRoot = $PSScriptRoot
$projectRoot = Split-Path -Parent $nativeRoot
$buildDirectory = Join-Path $nativeRoot "build-opencv"
$executable = Join-Path $buildDirectory "vision_camera.exe"
$ucrtDirectory = "C:\msys64\ucrt64\bin"
$msysDirectory = "C:\msys64\usr\bin"

if (-not (Test-Path -LiteralPath $executable)) {
    throw "vision_camera.exe bulunamadı. Önce README içindeki native build komutlarını çalıştırın."
}

$env:PATH = "$ucrtDirectory;$msysDirectory;$buildDirectory;$env:PATH"
$runArguments = @()
if ($InputVideo) {
    $runArguments += @("--input", $InputVideo)
} else {
    $runArguments += @("--camera", $Camera)
}
if ($OutputJsonl) {
    $runArguments += @("--output-jsonl", $OutputJsonl)
}
if ($MaxFrames -gt 0) {
    $runArguments += @("--max-frames", $MaxFrames)
}
if ($Headless) {
    $runArguments += "--headless"
}
if ($NoExpression) {
    $runArguments += "--no-expression"
}

Push-Location $projectRoot
try {
    & $executable @runArguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
