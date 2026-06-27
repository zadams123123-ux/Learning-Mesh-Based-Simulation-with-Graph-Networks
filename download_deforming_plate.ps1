param(
  [string]$OutputDir = ".\data"
)

$ErrorActionPreference = "Stop"

$DatasetName = "deforming_plate"
$DatasetDir = Join-Path $OutputDir $DatasetName
$BaseUrl = "https://storage.googleapis.com/dm-meshgraphnets/$DatasetName"
$Files = @("meta.json", "valid.tfrecord", "test.tfrecord", "train.tfrecord")

New-Item -ItemType Directory -Force $DatasetDir | Out-Null

foreach ($File in $Files) {
  $Uri = "$BaseUrl/$File"
  $OutFile = Join-Path $DatasetDir $File
  Write-Host "Downloading $Uri"
  curl.exe -L -C - --retry 50 --retry-delay 5 --connect-timeout 30 `
    -o $OutFile $Uri
}

Write-Host "$DatasetName dataset saved to $DatasetDir"
