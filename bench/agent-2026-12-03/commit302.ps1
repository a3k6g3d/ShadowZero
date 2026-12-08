Set-Location J:\ShadowZero
$msg = "STATUS 302: grep tool fixes - single-file paths are now searched (read_dir(root) on a file path used to fail and the per-file branch sat inside the Ok block, so any path=path.rs answered 'no occurrences found'), new grep_one_file helper reports files skipped for size (>= MAX_FILE_SIZE 10 MB) or non-UTF-8 in a '[skipped N file(s)...]' note on both hits and misses; unit test grep_searches_a_single_file_and_reports_what_it_skipped; cargo test -p shadowzero-serve target-dev 153 pass / 0 fail / 6 ignored incl the old glob/grep test and the previously transient a_thinking_reply FAIL (did not reproduce)"
cmd /c "git commit -m ""$msg"""
if ($LASTEXITCODE -ne 0) { exit 1 }
git log -1 --stat --format='%H%n%s'
"--- status after ---"
git status --porcelain | Select-String '^M|^A' | ForEach-Object Line
