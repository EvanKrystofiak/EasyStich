@echo off
rem Builds ..\EasyStitch.exe from EasyStitch.cs with the C# compiler that ships with
rem the .NET Framework in Windows (no Visual Studio or SDK needed).
setlocal
cd /d "%~dp0"
set CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe
if not exist "%CSC%" set CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe
if not exist "%CSC%" (
  echo Could not find csc.exe from the .NET Framework 4.
  exit /b 1
)
"%CSC%" /nologo /codepage:65001 /target:winexe /optimize+ /win32icon:easystitch.ico /reference:System.Windows.Forms.dll /out:..\EasyStitch.exe EasyStitch.cs
if errorlevel 1 exit /b 1
echo Built ..\EasyStitch.exe
