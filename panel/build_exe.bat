@echo off
REM Membungkus drone_panel.py menjadi dist\DroneControl.exe (jalankan di Windows)
cd /d "%~dp0"

echo Menutup DroneControl.exe yang sedang berjalan (jika ada)...
taskkill /IM DroneControl.exe /F >nul 2>&1
timeout /t 2 /nobreak >nul

echo Membersihkan build lama...
if exist dist rmdir /s /q dist
if exist build rmdir /s /q build
if exist dist (
    echo GAGAL: folder dist masih terkunci. Tutup DroneControl.exe / jendela Explorer di dalam dist, lalu ulangi.
    pause
    exit /b 1
)

python -m pip install pyinstaller
python -m PyInstaller --noconfirm --clean --onefile --windowed --name DroneControl drone_panel.py
if errorlevel 1 (
    echo.
    echo GAGAL membuat exe. Lihat pesan di atas.
    pause
    exit /b 1
)

echo.
echo Selesai: %~dp0dist\DroneControl.exe
pause
