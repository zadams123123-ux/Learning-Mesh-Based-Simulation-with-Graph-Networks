param(
  [string]$OutputDir = ".\data"
)

$ErrorActionPreference = "Stop"

$DatasetName = "flag_simple"
$DatasetDir = Join-Path $OutputDir $DatasetName
$BaseUrl = "https://storage.googleapis.com/dm-meshgraphnets/$DatasetName"
$Files = @("meta.json", "train.tfrecord", "valid.tfrecord", "test.tfrecord")

New-Item -ItemType Directory -Force $DatasetDir | Out-Null

foreach ($File in $Files) {
  $Uri = "$BaseUrl/$File"
  $OutFile = Join-Path $DatasetDir $File

  $Headers = Invoke-WebRequest -Uri $Uri -Method Head
  $RemoteLength = [int64]$Headers.Headers["Content-Length"]
  $LocalLength = 0
  if (Test-Path $OutFile) {
    $LocalLength = (Get-Item $OutFile).Length
  }

  if ($LocalLength -eq $RemoteLength) {
    Write-Host "Already complete: $OutFile ($LocalLength bytes)"
    continue
  }

  if ($LocalLength -gt 0) {
    Write-Host "Resuming $Uri"
    Write-Host "Local: $LocalLength bytes / Remote: $RemoteLength bytes"
  } else {
    Write-Host "Downloading $Uri"
    Write-Host "Remote size: $RemoteLength bytes"
  }

  curl.exe `
    --location `
    --continue-at - `
    --retry 20 `
    --retry-delay 5 `
    --retry-all-errors `
    --fail `
    --output $OutFile `
    $Uri

  $FinalLength = (Get-Item $OutFile).Length
  if ($FinalLength -ne $RemoteLength) {
    throw "Downloaded size mismatch for $File. Local: $FinalLength bytes; Remote: $RemoteLength bytes. Re-run this script to resume."
  }
}

Write-Host "flag_simple dataset saved to $DatasetDir"
