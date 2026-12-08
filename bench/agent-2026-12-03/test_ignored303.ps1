Set-Location J:\ShadowZero
$env:CARGO_TARGET_DIR = 'J:\ShadowZero\target-dev'
cargo test --release -p shadowzero-serve -- --ignored webtools::tests::a_blocked_page_is_rescued_by_the_reader --nocapture
Write-Output "exit: $LASTEXITCODE"
