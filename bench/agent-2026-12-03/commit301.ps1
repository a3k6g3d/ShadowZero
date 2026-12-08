# STATUS 301 commit (own hunks only: pure-add STATUS.md staged above; no pathspec).
Set-Location J:\ShadowZero
$msg = "STATUS 301: new live 8081 binary verified on recall - needle_test 8 items x 9,759 tokens run THROUGH the live rebuilt server (no park): found 8/8, needles at 8%-92% depth, hot tier default-on; closes 300's hash-change caveat with a measured recall check (hash db0a6ef6 caveat stands: other agents' uncommitted hunks, not reviewed line by line; perplexity/long_agree/58K depth not run on this binary); acf1116 (STATUS 300) pushed to origin/main d7a1063..acf1116, 0/0 in sync"
cmd /c "git commit -m ""$msg"""
if ($LASTEXITCODE -ne 0) { "COMMIT FAILED"; exit 1 }
git log --oneline -1
git show --stat --format= HEAD
"--- staged left ---"
git status --porcelain | Where-Object { $_ -match '^(M|A|R|D)' }
