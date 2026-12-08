$lines = Get-Content -Raw -Encoding UTF8 crates/shadowzero-serve/src/engine.rs
$all = $lines -split "`n"
foreach ($n in 560, 2814, 2828, 2842) {
    $l = $all[$n - 1]
    $idx = $l.IndexOf('im_end')
    $start = [Math]::Max(0, $idx - 12)
    $seg = $l.Substring($start, [Math]::Min(30, $l.Length - $start))
    $cps = ($seg.ToCharArray() | ForEach-Object { '{0:X4}' -f [int]$_ }) -join ' '
    Write-Output ("line {0}: {1}" -f $n, $cps)
}
