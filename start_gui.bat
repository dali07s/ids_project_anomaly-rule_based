@echo off
rem Launch the IDS desktop GUI from this project folder.
cd /d "%~dp0"
python ids_gui.py
if errorlevel 1 pause
