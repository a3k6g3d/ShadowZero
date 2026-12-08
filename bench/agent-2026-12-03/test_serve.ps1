$env:CARGO_TARGET_DIR = 'J:\ShadowZero\target-dev'
Set-Location J:\ShadowZero
cargo test --release -p shadowzero-serve 2>&1 | Out-String
