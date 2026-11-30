# Builds the phone app's release APK and signs it with your own key (docs/STATUS.md 247):
#   powershell -File tools\android_release.ps1
# The first run makes the key (outside the repository).  keytool and apksigner ask for its password themselves: it is never stored.
# Keep the key file and its password: Android installs a later version over this one only when it is signed with the same key.
param(
    [string]$KeyStore = "$env:USERPROFILE\.android\shadowzero-release.jks",
    [string]$Alias = 'shadowzero'
)
$ErrorActionPreference = 'Stop'
$app = (Resolve-Path (Join-Path $PSScriptRoot '..\clients\android')).Path

$line = Select-String -Path "$app\local.properties" -Pattern '^sdk\.dir=(.+)$'
if (-not $line) { throw "no sdk.dir in $app\local.properties" }
$sdk = $line.Matches[0].Groups[1].Value.Replace('\:', ':').Replace('\\', '\')
$buildTools = Get-ChildItem "$sdk\build-tools" -Directory | Sort-Object { [version]($_.Name -replace '-.*$', '') } | Select-Object -Last 1
$apksigner = Join-Path $buildTools.FullName 'apksigner.bat'
$keytool = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin\keytool.exe' } else { 'keytool.exe' }

if (-not (Test-Path $KeyStore)) {
    Write-Host "No signing key at $KeyStore yet, making it now. Choose a password (6 characters or more) and keep it safe."
    New-Item -ItemType Directory -Force (Split-Path $KeyStore) | Out-Null
    & $keytool -genkeypair -keystore $KeyStore -alias $Alias -keyalg RSA -keysize 4096 -validity 10000 -dname 'CN=ShadowZero'
    if ($LASTEXITCODE -ne 0) { throw 'keytool did not make the key' }
}

Push-Location $app
try {
    # an empty input: Gradle would otherwise read the keyboard meant for the password prompt
    $null | & .\gradlew.bat --offline testDebugUnitTest assembleRelease
    if ($LASTEXITCODE -ne 0) { throw 'the build failed' }
} finally { Pop-Location }

$out = "$app\app\build\outputs\apk\release"
$version = (Get-Content "$out\output-metadata.json" -Raw | ConvertFrom-Json).elements[0].versionName
# the signed copy goes outside the build folder: the next build empties that one
$dist = "$app\dist"
New-Item -ItemType Directory -Force $dist | Out-Null
$signed = "$dist\ShadowZero-Remote-$version.apk"
Write-Host "Signing with $KeyStore (the password is not shown as you type):"
& $apksigner sign --ks $KeyStore --ks-key-alias $Alias --v4-signing-enabled false --out $signed "$out\app-release-unsigned.apk"
if ($LASTEXITCODE -ne 0) { throw 'signing failed' }
& $apksigner verify --print-certs $signed
if ($LASTEXITCODE -ne 0) { throw "the signature of $signed did not verify" }
Write-Host "Signed APK: $signed"
