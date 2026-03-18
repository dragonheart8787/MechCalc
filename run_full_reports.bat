@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   MechCalc 一鍵完整驗證報告
echo ============================================================
echo.

echo [1/3] Elastic benchmark (load_fraction=0.02)...
echo       求解中，請稍候（約 30-60 秒）...
python -u -m validation.export_case_report --case large_deflection --load-fraction 0.02 --n-steps 8 -o artifacts/case_reports/benchmark -v
if errorlevel 1 (
    echo 錯誤：benchmark 報告失敗
    exit /b 1
)
echo.

echo [2/3] 線彈性範圍（較小載重 load_fraction=0.2）...
echo       求解中，請稍候（約 30-60 秒）...
python -u -m validation.export_case_report --case large_deflection --load-fraction 0.2 --n-steps 10 -o artifacts/case_reports/elastic -v
if errorlevel 1 (
    echo 錯誤：線彈性報告失敗
    exit /b 1
)
echo.

echo [3/3] 大撓度 demo...
echo       求解中，請稍候（約 1-2 分鐘）...
python -u -m validation.export_case_report --case large_deflection --load-fraction 1.0 --n-steps 8 -o artifacts/case_reports/demo -v
if errorlevel 1 (
    echo 錯誤：大撓度報告失敗
    exit /b 1
)
echo.

echo ============================================================
echo   完成
echo ============================================================
echo.
echo 報告位置：
echo   - Benchmark (validated)：artifacts\case_reports\benchmark\large_deflection\
echo   - 線彈性：artifacts\case_reports\elastic\large_deflection\
echo   - 大撓度 demo：artifacts\case_reports\demo\large_deflection\
echo.
echo 各目錄含：case_summary.json, case_report.md, loadstep_history.csv,
echo          load_disp.csv, force_displacement_curve.png,
echo          energy_balance_history.png, iteration_history.png
echo.
pause
