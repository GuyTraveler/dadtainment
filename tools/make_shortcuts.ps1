# Creates "DadTainment" shortcuts (Desktop and Start menu) that start
# laptop play with one click: tools\play_laptop.cmd with the C920 webcam.
#   powershell -ExecutionPolicy Bypass -File tools\make_shortcuts.ps1 [camera]
# Pin to the taskbar from the Start menu entry (right-click > Pin to
# taskbar): Windows doesn't let scripts pin.
param([string]$Camera = "C920")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$icon = Join-Path $PSScriptRoot "dadtainment.ico"
$shell = New-Object -ComObject WScript.Shell
$places = @(
    [Environment]::GetFolderPath("Desktop"),
    (Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs")
)
foreach ($dir in $places) {
    $link = $shell.CreateShortcut((Join-Path $dir "DadTainment.lnk"))
    $link.TargetPath = "$env:SystemRoot\System32\cmd.exe"
    $link.Arguments = "/c `"`"$root\tools\play_laptop.cmd`" $Camera`""
    $link.WorkingDirectory = $root
    $link.WindowStyle = 7  # minimized: no console flash
    $link.Description = "Play DadTainment on the TV with the webcam"
    if (Test-Path $icon) { $link.IconLocation = "$icon,0" }
    $link.Save()
    Write-Host "Created $($link.FullName)"
}
