# run_track.ps1 -- latih student untuk SATU lintasan (seed 1,2,3), lalu berhenti (waktu istirahat).
# Jalankan dari folder tools, env mlagents aktif:
#   .\run_track.ps1 -Build "E:\...\build\drone_project_TA.exe" -Track 1
#   .\run_track.ps1 -Build "..." -Track 2        # setelah istirahat
#   .\run_track.ps1 -Build "..." -Track 3
# Aman diulang: model yang sudah punya student_final dilewati oleh train_student_all.ps1.
param(
    [Parameter(Mandatory = $true)][string]$Build,
    [Parameter(Mandatory = $true)][ValidateSet(1,2,3)][int]$Track,
    [int[]]$Seeds = @(1, 2, 3)
)
$ErrorActionPreference = "Stop"

# 1. Pemeriksaan sebelum mulai
if (-not (Test-Path $Build)) { throw "Build tidak ditemukan: $Build" }
if ($Track -eq 1 -and (Test-Path "dagger\track1_seed1") -and -not (Test-Path "dagger\track1_seed1_pilot")) {
    throw "Folder pilot belum diarsipkan. Jalankan: Rename-Item dagger\track1_seed1 track1_seed1_pilot"
}
python -c "import torch; assert torch.cuda.is_available(), 'CUDA tidak tersedia'; print('CUDA OK:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "GPU tidak siap; jangan latih di CPU." }

# 2. Latih satu lintasan (3 seed, berurutan)
$t0 = Get-Date
.\train_student_all.ps1 -Build $Build -Tracks $Track -Seeds $Seeds
$jam = [math]::Round(((Get-Date) - $t0).TotalHours, 1)

# 3. Cadangkan hasil lintasan ini
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
$bak = "dagger_backup\track${Track}_$stamp"
New-Item -ItemType Directory -Force -Path $bak | Out-Null
foreach ($s in $Seeds) {
    $d = "dagger\track${Track}_seed${s}"
    if (Test-Path $d) { Copy-Item $d -Destination $bak -Recurse -Force }
    $l = "dagger\log_track${Track}_seed${s}.txt"
    if (Test-Path $l) { Copy-Item $l -Destination $bak -Force }
}
Copy-Item "dagger\train_times.csv" -Destination $bak -Force

# 4. Cek 'Device: cuda' pada log
foreach ($s in $Seeds) {
    $l = "dagger\log_track${Track}_seed${s}.txt"
    if (Test-Path $l) {
        $dev = (Select-String -Path $l -Pattern "Device:" | Select-Object -First 1).Line
        Write-Host "track${Track}_seed${s} -> $dev"
    }
}
Write-Host "Lintasan $Track selesai dalam $jam jam. Cadangan: $bak"
Write-Host ">> ISTIRAHAT. Lanjutkan evaluasi lintasan ini, lalu jalankan lintasan berikutnya."
