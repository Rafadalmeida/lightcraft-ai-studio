@echo off
chcp 65001 >nul
title LightCraft AI Studio
set PY="%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
set PYW="%LOCALAPPDATA%\Programs\Python\Python314\pythonw.exe"
if not exist %PY% (
    set PY=python
    set PYW=pythonw
)
echo.
echo  LIGHTCRAFT AI STUDIO
echo.
%PY% -c "import numpy, PIL, google.genai, rawpy" 2>nul
if errorlevel 1 (
    echo  A instalar bibliotecas em falta - so da primeira vez...
    %PY% -m pip install -U numpy pillow google-genai rawpy
)
del "%~dp0endereco.txt" 2>nul
start "" %PYW% "%~dp0app\studio.py"
echo  A abrir a janela do Studio...
for /l %%i in (1,1,15) do (
    if exist "%~dp0endereco.txt" goto pronto
    timeout /t 1 /nobreak >nul
)
echo.
echo  O Studio nao arrancou. Ve o ficheiro registo_studio.txt nesta pasta.
pause
exit /b 1
:pronto
set /p URL=<"%~dp0endereco.txt"
echo.
echo  LightCraft AI Studio a correr em %URL%
echo  (esta janela fecha sozinha daqui a uns segundos)
timeout /t 6 >nul
