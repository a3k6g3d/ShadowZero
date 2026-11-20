//! The addresses a phone can reach this server at (STATUS 191): the Tailscale address first (away from home it is the only one that works), then the LAN's.  Shown by the
//! desktop's Settings -> Remote access beside the pairing pin (`GET /pair/info`, loopback only), so the user copies the address into the app instead of looking it up.
//!
//! The tailnet address is what `tailscale ip -4` says (the CLI is in PATH or in `C:\Program Files\Tailscale`), else the IPv4 address of the adapter `ipconfig` names
//! Tailscale: not any 100.64.0.0/10 address, which a phone's mobile hotspot also uses.  The LAN address is the one the OS would send to the internet from.

use serde_json::{json, Value};
use std::net::Ipv4Addr;

/// 100.64.0.0/10, the carrier-grade NAT range Tailscale hands its addresses out of.
pub fn in_tailnet_range(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 100 && (o[1] & 0xC0) == 0x40
}

/// The IPv4 addresses of the adapter sections of `ipconfig` output whose header names Tailscale (an adapter's name is not translated).
pub fn tailscale_addrs_from_ipconfig(text: &str) -> Vec<Ipv4Addr> {
    let mut out = Vec::new();
    let mut in_ts = false;
    for line in text.lines() {
        let indented = line.starts_with(' ') || line.starts_with('\t');
        if !indented && line.trim_end().ends_with(':') {
            in_ts = line.to_lowercase().contains("tailscale");
            continue;
        }
        if in_ts && indented {
            for tok in line.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
                if let Ok(ip) = tok.parse::<Ipv4Addr>() {
                    if in_tailnet_range(ip) && !out.contains(&ip) {
                        out.push(ip);
                    }
                }
            }
        }
    }
    out
}

/// IPv4 addresses (one a line) in the range, from the CLI's output.
pub fn tailnet_addrs_from_cli(text: &str) -> Vec<Ipv4Addr> {
    text.lines().filter_map(|l| l.trim().parse::<Ipv4Addr>().ok()).filter(|ip| in_tailnet_range(*ip)).collect()
}

fn run_hidden(exe: &str, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new(exe);
    cmd.args(args).stdin(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // no console window
    }
    let o = cmd.output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).to_string())
}

/// This PC's Tailscale IPv4 addresses (none when Tailscale is not installed or not up).
pub fn tailnet_addrs() -> Vec<Ipv4Addr> {
    for exe in ["tailscale", r"C:\Program Files\Tailscale\tailscale.exe"] {
        if let Some(t) = run_hidden(exe, &["ip", "-4"]) {
            let v = tailnet_addrs_from_cli(&t);
            if !v.is_empty() {
                return v;
            }
        }
    }
    run_hidden("ipconfig", &[]).map(|t| tailscale_addrs_from_ipconfig(&t)).unwrap_or_default()
}

/// The address the OS sends internet traffic from (a UDP socket "connected" to a public address sends nothing).
pub fn lan_addr() -> Option<Ipv4Addr> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("8.8.8.8:80").ok()?;
    match s.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() && !in_tailnet_range(ip) => Some(ip),
        _ => None,
    }
}

/// The answer of `GET /pair/info` from what was found.  `bound_loopback`: the server listens on 127.0.0.1 only, so no phone can reach it whatever the address.
pub fn info(port: u16, bound_loopback: bool, tailnet: &[Ipv4Addr], lan: Option<Ipv4Addr>, hostname: &str) -> Value {
    let mut addresses: Vec<Value> = tailnet.iter().map(|ip| json!({"kind": "tailnet", "host": ip.to_string(), "url": format!("http://{ip}:{port}")})).collect();
    if let Some(ip) = lan {
        addresses.push(json!({"kind": "lan", "host": ip.to_string(), "url": format!("http://{ip}:{port}")}));
    }
    json!({
        "port": port,
        "hostname": hostname,
        "reachable_from_network": !bound_loopback,
        "tailscale": !tailnet.is_empty(),
        "addresses": addresses,
    })
}

/// `GET /pair/info` for a server bound to `bind`.
pub fn current(bind: std::net::SocketAddr) -> Value {
    let host = std::env::var("COMPUTERNAME").unwrap_or_default();
    info(bind.port(), bind.ip().is_loopback(), &tailnet_addrs(), lan_addr(), &host)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IPCONFIG: &str = "\
Windows IP Configuration


Ethernet adapter Ethernet 3:

   Connection-specific DNS Suffix  . :
   IPv4 Address. . . . . . . . . . . : 192.168.1.42
   Subnet Mask . . . . . . . . . . . : 255.255.255.0
   Default Gateway . . . . . . . . . : 192.168.1.1

Unknown adapter Tailscale:

   Connection-specific DNS Suffix  . : tail1234.ts.net
   IPv4 Address. . . . . . . . . . . : 100.95.23.34
   Subnet Mask . . . . . . . . . . . : 255.255.255.255
   Default Gateway . . . . . . . . . :

Wireless LAN adapter Local Area Connection* 2:

   IPv4 Address. . . . . . . . . . . : 100.72.0.9
";

    #[test]
    fn the_tailnet_range_is_100_64_to_100_127() {
        for (s, want) in [("100.64.0.0", true), ("100.95.23.34", true), ("100.127.255.255", true), ("100.63.255.255", false), ("100.128.0.1", false), ("10.0.0.1", false), ("192.168.1.1", false)] {
            assert_eq!(in_tailnet_range(s.parse().unwrap()), want, "{s}");
        }
    }

    #[test]
    fn only_the_tailscale_adapter_of_ipconfig_counts_not_any_address_in_the_range() {
        // the hotspot-like adapter has 100.72.0.9 (in the range too): not Tailscale's
        assert_eq!(tailscale_addrs_from_ipconfig(IPCONFIG), vec!["100.95.23.34".parse::<Ipv4Addr>().unwrap()]);
        assert!(tailscale_addrs_from_ipconfig("Ethernet adapter Ethernet:\n   IPv4 Address. . . : 100.70.1.1\n").is_empty());
        assert!(tailscale_addrs_from_ipconfig("").is_empty());
    }

    #[test]
    fn the_cli_answer_is_read_one_address_a_line_and_foreign_ranges_dropped() {
        assert_eq!(tailnet_addrs_from_cli("100.95.23.34\n"), vec!["100.95.23.34".parse::<Ipv4Addr>().unwrap()]);
        assert_eq!(tailnet_addrs_from_cli("100.95.23.34\r\n10.0.0.5\r\nnot an address\r\n").len(), 1);
        assert!(tailnet_addrs_from_cli("").is_empty());
    }

    #[test]
    fn the_info_lists_tailnet_first_and_says_when_the_server_is_loopback_only() {
        let t: Ipv4Addr = "100.95.23.34".parse().unwrap();
        let l: Ipv4Addr = "192.168.1.42".parse().unwrap();
        let v = info(8081, false, &[t], Some(l), "g0ds-pc");
        assert_eq!(v["port"], 8081);
        assert_eq!(v["reachable_from_network"], true);
        assert_eq!(v["tailscale"], true);
        assert_eq!(v["addresses"][0]["url"], "http://100.95.23.34:8081");
        assert_eq!(v["addresses"][0]["kind"], "tailnet");
        assert_eq!(v["addresses"][1]["url"], "http://192.168.1.42:8081");
        let v = info(9000, true, &[], None, "");
        assert_eq!(v["reachable_from_network"], false);
        assert_eq!(v["tailscale"], false);
        assert_eq!(v["addresses"].as_array().unwrap().len(), 0);
    }

    /// On this machine: the real addresses (prints them; the tailnet one is checked when Tailscale is up).  `-- --ignored --nocapture`
    #[test]
    #[ignore]
    fn this_machines_addresses() {
        let v = current("0.0.0.0:8081".parse().unwrap());
        println!("{v:#}");
        assert_eq!(v["reachable_from_network"], true);
    }
}
