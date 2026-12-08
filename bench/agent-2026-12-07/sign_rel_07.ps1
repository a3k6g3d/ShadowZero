# Sign the freshly built release APK with the user's own key (STATUS 247 flow, run interactively so the user types the password).
$ErrorActionPreference = 'Continue'
$log = 'J:\ShadowZero\bench\agent-2026-12-07\sign_rel_07.log'
function L($m) { "$((Get-Date -Format HH:mm:ss)) $m" | Out-File -Append -Encoding utf8 $log; Write-Host $m }
$host.UI.RawUI.WindowTitle = 'ShadowZero APK signer - type the password when asked'
$unsigned = 'J:\ShadowZero\clients\android\app\build\outputs\apk\release\app-release-unsigned.apk'
$apksigner = 'F:\Android\Sdk\build-tools\37.0.0\apksigner.bat'
$ks = "$env:USERPROFILE\.android\shadowzero-release.jks"

L "start. unsigned=$(Test-Path $unsigned) keystore=$(Test-Path $ks)"
$version = (Get-Content 'J:\ShadowZero\clients\android\app\build\outputs\apk\release\output-metadata.json' -Raw | ConvertFrom-Json).elements[0].versionName
$signed = "J:\ShadowZero\outputs\shadowzero-phone-release-$version.apk"
L "version $version -> $signed"

Read-Host 'Type the keystore password here (it is shown as you type, then press Enter)' | ForEach-Object { $pw = $_ }
L 'signing...'
& $apksigner sign --ks $ks --ks-key-alias shadowzero --ks-pass "pass:$pw" --key-pass "pass:$pw" --v4-signing-enabled false --out $signed $unsigned 2>&1 | Tee-Object -Append -FilePath $log | Out-Host
L "sign exit: $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) {
    Read-Host 'Signing failed. Maybe the key password differs from the store password - type the KEY password (Enter to skip)' | ForEach-Object { $kp = $_ }
    if ($kp) {
        & $apksigner sign --ks $ks --ks-key-alias shadowzero --ks-pass "pass:$pw" --key-pass "pass:$kp" --v4-signing-enabled false --out $signed $unsigned 2>&1 | Tee-Object -Append -FilePath $log | Out-Host
        L "sign2 exit: $LASTEXITCODE"
    }
}
if ($LASTEXITCODE -eq 0) {
    & $apksigner verify --print-certs $signed 2>&1 | Tee-Object -Append -FilePath $log | Out-Host
    L "verify exit: $LASTEXITCODE"
    L "SIGNED APK: $signed"
    Get-Item $signed | Select-Object Length, LastWriteTime | Out-Host
}
$pw = $null; $kp = $null
Read-Host 'Done - press Enter to close' | Out-Null
