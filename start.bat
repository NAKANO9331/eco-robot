@echo off
rem 雙擊啟動語音助理：載入模型後說「我準備好了，請說」，之後直接說話即可。關閉視窗或按 Ctrl+C 結束。
rem 接手臂：在後面加參數，例如  start.bat --arm real
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m eco_robot.voice.chat %* 2>nul
pause
