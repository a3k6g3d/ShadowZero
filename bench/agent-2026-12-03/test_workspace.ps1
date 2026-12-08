$env:CARGO_TARGET_DIR = 'J:\ShadowZero\target-dev'
Set-Location J:\ShadowZero
cargo test --release --workspace --lib 2>&1 | Select-String -Pattern 'test result|Running|error|FAILED|panicked' | Out-String
