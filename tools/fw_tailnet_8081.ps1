# Adds a tailnet-only inbound allow for ShadowZero's 8081 (runs elevated via UAC).
# RemoteAddress 100.64.0.0/10 = Tailscale CGNAT range: only tailnet peers may dial 8081,
# LAN/Internet stay blocked. Profile Any so it fires even on the Public Wi-Fi profile.
$log = 'J:\ShadowZero\target\fw.log'
"fw started $(Get-Date)" | Out-File $log
try {
    Remove-NetFirewallRule -DisplayName 'ShadowZero 8081 (tailnet only)' -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName 'ShadowZero 8081 (tailnet only)' `
        -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8081 `
        -RemoteAddress 100.64.0.0/10 -Profile Any -ErrorAction Stop | Out-Null
    "rule added $(Get-Date)" | Out-File $log -Append
} catch {
    "rule FAILED: $($_.Exception.Message) $(Get-Date)" | Out-File $log -Append
}
