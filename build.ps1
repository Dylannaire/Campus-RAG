. "$PSScriptRoot\env.ps1"
Set-Location $PSScriptRoot
& '.\venv\Scripts\python.exe' build_db.py

