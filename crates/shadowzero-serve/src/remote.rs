//! The phone as a remote for the PC's chat window (STATUS 198).
//!
//! The phone app used to run the agent loop itself, with its own copy of the system prompt and
//! none of the page's pinned notes, rollover or recall, so a chat behaved differently there.  Now
//! the ShadowZero window open on this PC (the page, `ui.rs`) does the work for both: the phone
//! sends its message here, the server passes it to that window over `/v1/events` as a `remote`
//! event, the window runs it exactly as if it had been typed there, and the phone follows along
//! through the live-sync events (events.rs).  With no window open the phone is told the PC
//! window is closed.
//!
//! What lives here is the bookkeeping: which windows are open (a page subscribes with
//! `?host=<its id>`, from this machine only; the newest one is the one that gets the work), the
//! requests waiting for the window's answer (it acks each one over `POST /v1/remote/ack`), and
//! which chats are running in a window right now (so a phone that connects later knows).

use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Mutex;
use tokio::sync::oneshot;

#[derive(Default)]
pub struct Remote {
    /// The open host windows, oldest first: the last one gets the work.
    hosts: Mutex<Vec<String>>,
    /// Requests sent to a window and waiting for its ack, by request id.
    pending: Mutex<HashMap<String, oneshot::Sender<Value>>>,
    /// Chats running in a window now: chat id -> the window running it.
    runs: Mutex<HashMap<String, String>>,
}

impl Remote {
    /// The window that gets the work: the most recently opened one still connected.
    pub fn host(&self) -> Option<String> {
        self.hosts.lock().unwrap().last().cloned()
    }

    /// A window opened its events stream (a reconnect moves it to the end: it is the newest).
    pub fn add_host(&self, id: &str) {
        let mut h = self.hosts.lock().unwrap();
        h.retain(|x| x != id);
        h.push(id.to_string());
    }

    /// A window's stream ended: forget it, and return the chats it was running (now stopped).
    pub fn remove_host(&self, id: &str) -> Vec<String> {
        self.hosts.lock().unwrap().retain(|x| x != id);
        let mut runs = self.runs.lock().unwrap();
        let gone: Vec<String> = runs.iter().filter(|(_, h)| *h == id).map(|(s, _)| s.clone()).collect();
        for s in &gone {
            runs.remove(s);
        }
        gone
    }

    /// Wait for the window's answer to request `req`.
    pub fn expect(&self, req: &str) -> oneshot::Receiver<Value> {
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(req.to_string(), tx);
        rx
    }

    /// Give up on a request that timed out.
    pub fn forget(&self, req: &str) {
        self.pending.lock().unwrap().remove(req);
    }

    /// The window answered request `req`; false when nobody was waiting for it.
    pub fn ack(&self, req: &str, v: Value) -> bool {
        match self.pending.lock().unwrap().remove(req) {
            Some(tx) => tx.send(v).is_ok(),
            None => false,
        }
    }

    /// A window started or ended a run in chat `session`.
    pub fn set_run(&self, session: &str, host: &str, running: bool) {
        let mut runs = self.runs.lock().unwrap();
        if running {
            runs.insert(session.to_string(), host.to_string());
        } else {
            runs.remove(session);
        }
    }

    pub fn running(&self, session: &str) -> bool {
        self.runs.lock().unwrap().contains_key(session)
    }

    /// `GET /v1/remote/state`: is a window open, and is this chat running in it.
    pub fn state(&self, session: Option<&str>) -> Value {
        json!({"host": self.host().is_some(), "running": session.map(|s| self.running(s)).unwrap_or(false)})
    }
}

/// The event that tells a window to do something for the phone.
pub fn command(target: &str, req: &str, action: &str, from: Option<&str>, body: &Value) -> Value {
    let mut v = json!({"kind": "remote", "target": target, "req": req, "action": action, "from": from});
    if let (Some(o), Some(b)) = (v.as_object_mut(), body.as_object()) {
        for k in ["session", "new", "project_id", "text", "files", "images", "effort"] {
            if let Some(x) = b.get(k) {
                o.insert(k.into(), x.clone());
            }
        }
    }
    v
}

/// The event for a chat that started or stopped running in a window (`moved_to`: the window rolled
/// the chat over into a new one, which the phone should follow).
pub fn run_event(session: &str, running: bool, moved_to: Option<&str>) -> Value {
    let mut v = json!({"kind": "run", "session": session, "running": running});
    if let Some(m) = moved_to {
        v["moved_to"] = json!(m);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_window_gets_the_work_and_a_closed_one_stops_its_runs() {
        let r = Remote::default();
        assert_eq!(r.host(), None);
        r.add_host("page-a");
        r.add_host("page-b");
        assert_eq!(r.host().as_deref(), Some("page-b"));
        r.add_host("page-a"); // reconnected: newest again
        assert_eq!(r.host().as_deref(), Some("page-a"));
        r.set_run("c1", "page-a", true);
        r.set_run("c2", "page-b", true);
        assert!(r.running("c1"));
        assert_eq!(r.remove_host("page-a"), vec!["c1".to_string()]);
        assert!(!r.running("c1") && r.running("c2"));
        assert_eq!(r.host().as_deref(), Some("page-b"));
        assert_eq!(r.state(Some("c2")), json!({"host": true, "running": true}));
    }

    #[tokio::test]
    async fn an_ack_reaches_the_request_that_waits_for_it() {
        let r = Remote::default();
        let rx = r.expect("q1");
        assert!(!r.ack("nobody", json!({})));
        assert!(r.ack("q1", json!({"ok": true})));
        assert_eq!(rx.await.unwrap(), json!({"ok": true}));
    }

    #[test]
    fn a_command_carries_only_the_message_fields() {
        let b = json!({"session": "c1", "text": "hi", "images": ["data:x"], "secret": 1});
        let v = command("page-a", "q1", "send", Some("phone-1"), &b);
        assert_eq!(v["target"], "page-a");
        assert_eq!(v["text"], "hi");
        assert!(v.get("secret").is_none());
        assert_eq!(run_event("c1", false, Some("c2"))["moved_to"], "c2");
    }
}
