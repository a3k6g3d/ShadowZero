New-NetFirewallRule -DisplayName 'ShadowZero APK 8093' -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8093 -Profile Any | Out-Null
