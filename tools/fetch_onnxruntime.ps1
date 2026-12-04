# Fetches the official ONNX Runtime DirectML build and DirectML.dll for
# laptop play (src/pose/desktop): Microsoft's own NuGet packages, pinned by
# version and SHA-256, the DLLs taken out unchanged and their Authenticode
# signatures checked (signed by Microsoft). The same way the phones ship
# libonnxruntime.so from Microsoft's Maven package.
#
#   powershell -ExecutionPolicy Bypass -File tools\fetch_onnxruntime.ps1 [<out dir>]
#
# Default out dir: target\onnxruntime-dml. tools\play_laptop.cmd runs this
# when the DLLs are missing and copies them next to the engine.
#
# Packages (nuget.org):
#   Microsoft.ML.OnnxRuntime.DirectML 1.24.4  (MIT)  runtimes/win-x64/native/onnxruntime.dll
#   Microsoft.AI.DirectML 1.15.4      (Microsoft license, redistributable)  bin/x64-win/DirectML.dll
# 1.24.4 is the newest ONNX Runtime with DirectML (ONNX Runtime API 24; the
# engine asks for API 24 on Windows). DirectML 1.15.4 is the version that
# package depends on.
param([string]$Out = "")
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
if ($Out -eq "") { $Out = Join-Path $Root "target\onnxruntime-dml" }
$Packages = @(
    @{ Id = "microsoft.ml.onnxruntime.directml"; Version = "1.24.4";
       Sha256 = "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681";
       Files = @("runtimes/win-x64/native/onnxruntime.dll") },
    @{ Id = "microsoft.ai.directml"; Version = "1.15.4";
       Sha256 = "4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9";
       Files = @("bin/x64-win/DirectML.dll") }
)
New-Item -ItemType Directory -Force $Out | Out-Null
$Work = Join-Path $Out "download"
New-Item -ItemType Directory -Force $Work | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($p in $Packages) {
    $name = "$($p.Id).$($p.Version).nupkg"
    $pkg = Join-Path $Work $name
    if (-not (Test-Path $pkg)) {
        $url = "https://api.nuget.org/v3-flatcontainer/$($p.Id)/$($p.Version)/$name"
        Write-Host "Downloading $url"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile "$pkg.part"
        Move-Item -Force "$pkg.part" $pkg
    }
    $sum = (Get-FileHash -Algorithm SHA256 $pkg).Hash.ToLower()
    if ($sum -ne $p.Sha256) {
        Remove-Item -Force $pkg
        throw "$name has SHA-256 $sum, expected $($p.Sha256)"
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($pkg)
    try {
        foreach ($f in $p.Files) {
            $entry = $zip.GetEntry($f)
            if ($null -eq $entry) { throw "$name has no $f" }
            $dest = Join-Path $Out (Split-Path -Leaf $f)
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
            $sig = Get-AuthenticodeSignature $dest
            if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "O=Microsoft Corporation") {
                Remove-Item -Force $dest
                throw "$dest is not validly signed by Microsoft ($($sig.Status): $($sig.SignerCertificate.Subject))"
            }
            Write-Host "$dest  ($($p.Id) $($p.Version), signed: $($sig.SignerCertificate.Subject.Split(',')[0]))"
        }
    } finally {
        $zip.Dispose()
    }
}
