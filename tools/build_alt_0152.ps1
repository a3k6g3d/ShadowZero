# One-off: build the reverted v0.1.52 binaries into the altbuild target dir
# for tools/swap_and_relaunch.ps1 to pick up.
$log = 'J:\ShadowZero\target\build_alt_0152.log'
"build started $(Get-Date)" | Out-File $log
$env:CARGO_TARGET_DIR = 'J:\ShadowZero\target\altbuild'
Set-Location 'J:\ShadowZero'
cargo build --release -p shadowzero -p shadowzero-ui *>> $log
"cargo exit $LASTEXITCODE $(Get-Date)" | Out-File $log -Append
