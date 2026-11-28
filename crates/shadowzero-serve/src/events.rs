//! The push channel for the browser UI (docs/PLAN_UI_2026-11-17.md, feature 1).
//!
//! Until now the UI learned everything by polling `/v1/telemetry` once a second, and
//! the tool loop was driven entirely from the browser.  This hub lets the server
//! *push* instead: `/v1/events` is a Server-Sent-Events stream fed from here, and
//! every browser tab gets the same telemetry ticks, engine-status changes and tool
//! results the moment they happen, rather than up to a second after.
//!
//! The hub is one `tokio::sync::broadcast` channel of JSON values.  A broadcast
//! channel drops a message for a receiver that has fallen too far behind rather than
//! growing without bound, which is the right trade for a UI: a tab that stalls
//! simply misses a tick and the next one is still current (telemetry is a snapshot,
//! not a delta).  Subscribers that vanish are dropped by the channel itself.

use serde_json::Value;
use tokio::sync::broadcast;

/// Cap on the number of undelivered events a slow tab may fall behind by before its
/// missed ones are dropped.  Telemetry ticks are 1/s, so this is a few seconds of
/// grace before a lagging tab resynchronises on the next snapshot.
const CAPACITY: usize = 256;

#[derive(Clone)]
pub struct EventHub {
    tx: broadcast::Sender<Value>,
}

impl EventHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(CAPACITY);
        Self { tx }
    }

    /// Send an event to every subscribed tab.  With no subscriber the message is
    /// simply dropped - publishing must never block or fail a request that produced
    /// it (a tool result is returned to the browser on its own HTTP response too).
    pub fn publish(&self, event: Value) {
        let _ = self.tx.send(event);
    }

    /// A fresh receiver starting at the next event published after this call.
    pub fn subscribe(&self) -> broadcast::Receiver<Value> {
        self.tx.subscribe()
    }
}

impl Default for EventHub {
    fn default() -> Self {
        Self::new()
    }
}

// ---- live chat sync: every window showing a saved chat sees the others' turns as they happen
//
// Two kinds of event let the PC page and the phone show one chat at the same time:
// `{"kind":"session","id":..,"client":..}` whenever a saved chat is written, renamed or deleted
// (the windows then reload that chat or their chat list), and `{"kind":"live","session":..,
// "client":..,"phase":"start"|"end"}` / `{.., "content":..}` / `{.., "reasoning":..}` for a
// reply while it is being generated, so a window that did not ask for it can draw it as it comes.
// `client` is the window that caused the event (the `X-Shadow-Client` header it sent), so it can
// skip its own.  A subscriber that only wants these asks for `/v1/events?kinds=session,live`
// (a phone on a cellular link has no use for the 1/s telemetry ticks).

/// A chat or client id from a request header: short, and only `[A-Za-z0-9_-]` (it goes back out
/// in every event and the page compares it with its own; anything else is treated as absent).
pub fn tag(v: Option<&str>) -> Option<String> {
    let s = v?.trim();
    (!s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
        .then(|| s.to_string())
}

/// The kinds a subscriber asked for in `?kinds=a,b` (None: every kind, the old behaviour).
pub fn kinds(param: &str) -> Option<Vec<String>> {
    let v: Vec<String> = param.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    (!v.is_empty()).then_some(v)
}

/// Whether an event goes to a subscriber that asked for `kinds` (a `lagged` notice always does:
/// it tells the window it missed events and should reload what it shows).
pub fn wanted(kinds: &Option<Vec<String>>, ev: &Value) -> bool {
    let Some(k) = kinds else { return true };
    let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
    kind == "lagged" || k.iter().any(|x| x == kind)
}

/// The event for a saved chat that changed (`deleted` when it is gone).
pub fn session_changed(id: &str, client: Option<&str>, deleted: bool) -> Value {
    let mut v = serde_json::json!({"kind": "session", "id": id, "client": client});
    if deleted {
        v["deleted"] = Value::Bool(true);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_plain_short_ids_are_tags() {
        assert_eq!(tag(Some(" c1a205c03b2f4 ")), Some("c1a205c03b2f4".into()));
        assert_eq!(tag(Some("page-7_x")), Some("page-7_x".into()));
        assert_eq!(tag(Some("")), None);
        assert_eq!(tag(Some("a\"b")), None);
        assert_eq!(tag(Some(&"x".repeat(65))), None);
        assert_eq!(tag(None), None);
    }

    #[test]
    fn a_subscriber_gets_the_kinds_it_asked_for_and_the_lagged_notice() {
        let k = kinds("session, live");
        assert!(wanted(&k, &json!({"kind": "live"})));
        assert!(wanted(&k, &json!({"kind": "session"})));
        assert!(wanted(&k, &json!({"kind": "lagged"})));
        assert!(!wanted(&k, &json!({"kind": "telemetry"})));
        assert!(wanted(&kinds(""), &json!({"kind": "telemetry"})), "no filter: everything");
    }

    #[test]
    fn a_session_event_names_the_chat_and_the_window() {
        assert_eq!(session_changed("c1", Some("p"), false), json!({"kind": "session", "id": "c1", "client": "p"}));
        assert_eq!(session_changed("c1", None, true)["deleted"], json!(true));
    }
}
