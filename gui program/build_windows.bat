@echo off
REM One-folder Windows build of the GUI with PyInstaller. The package attached to the Release
REM (SteelFramePerformanceState_v2.1_windows.zip) is built with this script. Not needed to run the tool from source.
REM Requires:  python -m pip install -r requirements-build.txt
REM The fixture is added so that "SteelFramePerformanceState.exe --self-test out.json" works in the package.
setlocal
cd /d "%~dp0"
python -m PyInstaller --noconfirm --onedir --windowed --add-data "assets;assets" --add-data "tests\fixtures\gui_fixture.csv.gz;tests\fixtures" --collect-all customtkinter --collect-submodules matplotlib --hidden-import PIL._tkinter_finder --exclude-module sklearn --exclude-module scipy --exclude-module pandas --exclude-module joblib --name SteelFramePerformanceState app.py
if errorlevel 1 goto :error
echo.
echo Build written to dist\SteelFramePerformanceState
echo Delete the folders build and dist and the file SteelFramePerformanceState.spec after copying the package.
endlocal
exit /b 0
:error
echo Build failed (is PyInstaller installed?)
endlocal
exit /b 1
