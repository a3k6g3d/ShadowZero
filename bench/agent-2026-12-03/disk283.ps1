# What disk is J: on, and how fast is it sequential vs 20KB random (like PLE rows)?
$ErrorActionPreference = 'Continue'
$assoc = Get-CimInstance -Query "ASSOCIATORS OF {Win32_LogicalDisk='J:'} WHERE ResultClass=Win32_DiskDrive"
foreach ($d in $assoc) { "J: on: $($d.Model) [$($d.MediaType) $($d.BusType)] size $([math]::Round($d.Size/1GB)) GB" }

$dir = 'J:\Models\Lygodactylus-Qwen3.8-Flash-Next-Uncensored-exl3-mixD18'
$big = Get-ChildItem $dir -Filter *.safetensors | Sort-Object Length -Descending | Select-Object -First 1
"seq test file: $($big.Name) $([math]::Round($big.Length/1GB,2)) GB"

# Sequential: read the whole file in 8 MB chunks (cache flushed by reading another file first? no, just time it; run twice)
foreach ($pass in 1..2) {
  $fs = [IO.File]::OpenRead($big.FullName)
  $buf = New-Object byte[] 8388608
  $sw = [Diagnostics.Stopwatch]::StartNew(); $tot = 0L
  while (($n = $fs.Read($buf, 0, $buf.Length)) -gt 0) { $tot += $n }
  $fs.Close()
  $s = $sw.Elapsed.TotalSeconds
  "seq pass $pass : $([math]::Round($tot/1MB)) MB in $([math]::Round($s,2)) s = $([math]::Round($tot/1MB/$s,1)) MB/s"
}

# Random 20,482-byte reads, 16 threads (like the PLE row path): 4096 reads = 84 MB
$path = $big.FullName
$nsz = 20482
$jobs = 1..16 | ForEach-Object {
  Start-ThreadJob -ScriptBlock {
    param($p, $nsz, $n)
    $fs = [IO.File]::OpenRead($p); $buf = New-Object byte[] $nsz
    $max = $fs.Length - $nsz
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt $n; $i++) { $fs.Seek(($i * 7919 % $max), 'Begin') | Out-Null; $fs.Read($buf, 0, $nsz) | Out-Null }
    $s = $sw.Elapsed.TotalSeconds
    $fs.Close()
    "$n reads in $([math]::Round($s,2)) s = $([math]::Round($n * $nsz / 1MB / $s, 1)) MB/s"
  } -ArgumentList $path, $nsz, 256
}
$jobs | Wait-Job | Receive-Job | ForEach-Object { "rand16: $_" }
$jobs | Remove-Job
