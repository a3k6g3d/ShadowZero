Set-Location J:\ShadowZero
$blob = git show HEAD:docs/STATUS.md
Write-Output "total lines: $($blob.Count)"
2725..2733 | ForEach-Object { "{0}: {1}" -f $_, $blob[$_-1] }
