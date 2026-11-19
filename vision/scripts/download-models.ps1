param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$visionRoot = Split-Path -Parent $PSScriptRoot
$assetsDirectory = Join-Path $visionRoot "assets"
New-Item -ItemType Directory -Force -Path $assetsDirectory | Out-Null

$models = @(
    @{
        Name = "face_detection_yunet_2026may.onnx"
        Url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx"
        Sha256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
    },
    @{
        Name = "facial_expression_recognition_mobilefacenet_2022july.onnx"
        Url = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx"
        Sha256 = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
    },
    @{
        Name = "face_landmarker.task"
        Url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        Sha256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    },
    @{
        Name = "hand_landmarker.task"
        Url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        Sha256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
    },
    @{
        Name = "pose_landmarker_lite.task"
        Url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        Sha256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
    }
)

foreach ($model in $models) {
    $destination = Join-Path $assetsDirectory $model.Name
    $mustDownload = $Force -or -not (Test-Path -LiteralPath $destination)
    if (-not $mustDownload) {
        $currentHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $destination).Hash.ToLowerInvariant()
        $mustDownload = $currentHash -ne $model.Sha256
    }

    if ($mustDownload) {
        Write-Host "Downloading $($model.Name)..."
        Invoke-WebRequest -Uri $model.Url -OutFile $destination
    } else {
        Write-Host "Already verified: $($model.Name)"
    }

    $actualHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $destination).Hash.ToLowerInvariant()
    if ($actualHash -ne $model.Sha256) {
        throw "SHA-256 mismatch for $($model.Name). Expected $($model.Sha256), got $actualHash"
    }
}

Write-Host "All model assets are present and verified in $assetsDirectory"
