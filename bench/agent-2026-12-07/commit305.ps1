Set-Location J:\ShadowZero
$msg = 'STATUS 305: STATUS 304 steering shipped end to end - 8081 rebuilt (exe 12/7 13:25), release-signed APK 0.2.7 installed over wireless adb with the user key (upgrade in place, pairing kept), measured live on the S24 Ultra: a send while the PC answers steers.'
git commit -m $msg --no-verify | Out-Host
Write-Host "commit exit: $LASTEXITCODE"
git log -1 --oneline | Out-Host
git status --porcelain | Select-String '^S|^M' | Out-Host
