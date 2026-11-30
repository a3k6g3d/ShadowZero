//! The notes vault (docs/STATUS.md 188): notes that outlive a chat, as plain markdown files in one folder, one sub-folder a project (`General` for a chat
//! outside a project).  The folder is an Obsidian vault as it is (open it with "Open folder as vault"): a note is `Name.md`, its first lines a small
//! front matter (`created`, `updated`), links between notes are `[[Name]]`; ShadowZero reads what the user changes there and the user sees what the model
//! writes.  The files are the truth: nothing is kept in memory but the search index, every read goes to the disk.
//!
//! The model has three tools: `note_write` (replace, append, change one passage, delete to the vault's `.trash`), `note_read` (a note with line numbers,
//! its links and the notes linking to it; without a name the list of the project's notes) and `note_search` (keywords and meaning together: the same
//! index as the `search` tool, `semsearch::Corpus`, over the vault).  A note just written is in the index at once (keywords), its vectors follow on a
//! thread; changes made outside (Obsidian) are picked up by a rescan at most every few seconds, on the next search.
//!
//! Where: `SHADOWZERO_VAULT_DIR`, else `<Documents>\ShadowZero Vault`.  Off with `SHADOWZERO_VAULT=0` (the tools are then not offered).
//! Writes are atomic (a temporary file renamed over the note), one at a time in this process (two slots can serve two requests at once), and a note
//! changed on disk between the read and the write (the user saving it in Obsidian) is read again and the change applied to the new text.

use crate::semsearch::{self, Corpus, Rank};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

/// The longest note, in characters: a longer one should be split into notes that link to each other.
pub const MAX_NOTE_CHARS: usize = 100_000;
/// The folder of a chat that is in no project.
pub const DEFAULT_FOLDER: &str = "General";
const TRASH: &str = ".trash";
const READ_LINES: usize = 200;
const OUT_CLIP: usize = 12_000;
const LIST_MAX: usize = 60;
const MAX_REL_CHARS: usize = 200;
const MAX_NAME_CHARS: usize = 100;
/// More notes than this: the notes that link to a note are not looked for (each read would read them all).
const BACKLINK_MAX_NOTES: usize = 3_000;
/// How often a search rescans the vault for changes made outside (the scan only reads the folders' entries).
const RESCAN: Duration = Duration::from_secs(5);
const NOTE_HINT: &str = "(read a whole note with note_read path=...)";

/// Whether the vault tools are offered: on unless `SHADOWZERO_VAULT=0`.
pub fn enabled() -> bool {
    !matches!(
        std::env::var("SHADOWZERO_VAULT").ok().as_deref().map(str::trim),
        Some("0") | Some("off") | Some("false")
    )
}

/// The vault folder: `SHADOWZERO_VAULT_DIR`, else `ShadowZero Vault` in the user's Documents folder.
pub fn root() -> PathBuf {
    if let Some(d) = std::env::var_os("SHADOWZERO_VAULT_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    documents_dir().join("ShadowZero Vault")
}

#[cfg(windows)]
fn documents_dir() -> PathBuf {
    // the known folder (it may have been moved, to OneDrive for one), else %USERPROFILE%\Documents
    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);
    #[link(name = "shell32")]
    extern "system" {
        fn SHGetKnownFolderPath(rfid: *const Guid, flags: u32, token: *mut std::ffi::c_void, path: *mut *mut u16) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(pv: *mut std::ffi::c_void);
    }
    const FOLDERID_DOCUMENTS: Guid = Guid(0xFDD39AD0, 0x238F, 0x46AF, [0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7]);
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: the documented call; the returned string is NUL-terminated and freed with CoTaskMemFree (also on failure, as documented)
    let found = unsafe {
        let hr = SHGetKnownFolderPath(&FOLDERID_DOCUMENTS, 0, std::ptr::null_mut(), &mut p);
        let s = if hr >= 0 && !p.is_null() {
            let mut n = 0usize;
            while *p.add(n) != 0 {
                n += 1;
            }
            Some(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
        } else {
            None
        };
        if !p.is_null() {
            CoTaskMemFree(p.cast());
        }
        s
    };
    match found {
        Some(s) if !s.is_empty() => PathBuf::from(s),
        _ => home_documents(),
    }
}

#[cfg(not(windows))]
fn documents_dir() -> PathBuf {
    home_documents()
}

fn home_documents() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map_or_else(|| std::env::temp_dir().join("shadowzero"), PathBuf::from)
        .join("Documents")
}

// ---- the project of the request being served (set by the HTTP route around one tool call; the tools run on the thread that set it)

thread_local! {
    static PROJECT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Runs `f` with `project` (the name of the chat's project) as the project of the vault tools it calls.
pub fn with_project<R>(project: Option<String>, f: impl FnOnce() -> R) -> R {
    let old = PROJECT.with(|p| p.replace(project));
    let r = f();
    PROJECT.with(|p| *p.borrow_mut() = old);
    r
}

/// The vault folder of a project: its name made safe for a folder, or `General`.
pub fn folder_for_project(name: Option<&str>) -> String {
    name.and_then(clean_name).unwrap_or_else(|| DEFAULT_FOLDER.to_string())
}

// ---- names

/// One part of a path made safe for Windows and for Obsidian's links: the characters neither allows (`<>:"/\|?*`, `#^[]`, control characters) become spaces, runs of
/// space one, no leading dot (a hidden folder: `.obsidian`, `.trash`), no trailing dot or space, at most `MAX_NAME_CHARS`, a reserved device name (`CON`, `NUL`, `COM1`...) gets `_`.
/// None when nothing is left.
pub fn clean_name(s: &str) -> Option<String> {
    let mapped: String = s
        .chars()
        .map(|c| if c.is_control() || "<>:\"/\\|?*#^[]".contains(c) { ' ' } else { c })
        .collect();
    let mut out = mapped.split_whitespace().collect::<Vec<_>>().join(" ");
    out = out.trim_start_matches(['.', ' ']).to_string();
    if out.chars().count() > MAX_NAME_CHARS {
        out = out.chars().take(MAX_NAME_CHARS).collect();
    }
    out = out.trim_end_matches(['.', ' ']).to_string();
    if out.is_empty() {
        return None;
    }
    let stem = out.split('.').next().unwrap_or("").to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((stem.starts_with("COM") || stem.starts_with("LPT")) && stem.len() == 4 && stem.as_bytes()[3].is_ascii_digit());
    if reserved {
        out.push('_');
    }
    Some(out)
}

/// A note's name as the model or a link gives it, parsed: whether it starts at the vault's top (`/...`, or a full path inside the vault), and its parts (the last one
/// ending in `.md`).  `[[...]]`, quotes, an alias (`|...`) and a heading (`#...`) are dropped; `..` is refused, as is a full path outside the vault.
fn parse(root: &Path, raw: &str) -> Result<(bool, Vec<String>), String> {
    let mut s = raw.trim().trim_matches(['"', '\'', '`']).trim().to_string();
    if let Some(inner) = s.strip_prefix("[[").and_then(|x| x.strip_suffix("]]")) {
        s = inner.to_string();
    }
    if let Some(i) = s.find('|') {
        s.truncate(i);
    }
    if let Some(i) = s.find('#') {
        s.truncate(i);
    }
    let mut s = s.trim().replace('\\', "/");
    let mut top = false;
    let absolute = s.starts_with("//") || (s.len() >= 2 && s.as_bytes()[1] == b':' && s.as_bytes()[0].is_ascii_alphabetic());
    if absolute {
        let r = root.to_string_lossy().replace('\\', "/");
        let r = r.trim_end_matches('/');
        let under = s.get(..r.len()).is_some_and(|h| h.eq_ignore_ascii_case(r)) && s.get(r.len()..).is_some_and(|t| t.is_empty() || t.starts_with('/'));
        if under {
            s = s[r.len()..].to_string();
            top = true;
        } else {
            return Err(format!("{raw} is outside the notes vault ({}): give a note's name, or a path inside the vault", root.display()));
        }
    }
    if s.starts_with('/') {
        top = true;
    }
    let mut parts = Vec::new();
    for p in s.split('/') {
        let p = p.trim();
        if p == ".." {
            return Err(format!("{raw}: '..' is not allowed in a note's path"));
        }
        if p.is_empty() || p == "." {
            continue;
        }
        if let Some(c) = clean_name(p) {
            parts.push(c);
        }
    }
    Ok((top, parts))
}

/// `parts` as a note's path under the vault: the last part ends in `.md`.
fn note_path(parts: &[String]) -> Result<String, String> {
    let mut parts = parts.to_vec();
    let Some(last) = parts.last_mut() else {
        return Err("give the note's name (path)".into());
    };
    if !last.to_ascii_lowercase().ends_with(".md") {
        last.push_str(".md");
    }
    let rel = parts.join("/");
    if rel.chars().count() > MAX_REL_CHARS {
        return Err(format!("the note's path is longer than {MAX_REL_CHARS} characters: give it a shorter name"));
    }
    Ok(rel)
}

/// The name of a note as a link gives it: the file name without `.md`.
fn stem(rel: &str) -> &str {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    match name.len().checked_sub(3).and_then(|n| Some((n, name.get(n..)?))) {
        Some((n, ext)) if ext.eq_ignore_ascii_case(".md") => &name[..n],
        _ => name,
    }
}

/// `rel` as it is spelled on the disk (Windows does not care about case, the index and the answers do): each part matched in its folder, exactly or else without case.
/// None when a part is not there.
fn on_disk(root: &Path, rel: &str) -> Option<String> {
    let mut dir = root.to_path_buf();
    let mut out: Vec<String> = Vec::new();
    for part in rel.split('/').filter(|p| !p.is_empty()) {
        if !dir.join(part).exists() {
            return None;
        }
        let names: Vec<String> = std::fs::read_dir(&dir).ok()?.flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        let name = names.iter().find(|n| *n == part).or_else(|| names.iter().find(|n| n.to_lowercase() == part.to_lowercase()))?.clone();
        dir = dir.join(&name);
        out.push(name);
    }
    Some(out.join("/"))
}

// ---- the files

/// The notes under the vault (`.md` files, not in a folder whose name starts with a dot: `.obsidian`, `.trash`): (path under the vault with `/`, full path, stamp) - the scan of the index.
pub fn scan_notes(root: &Path) -> Vec<(String, PathBuf, (u64, u64))> {
    let mut out = vec![];
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let Ok(meta) = e.metadata() else { continue };
            let path = e.path();
            if meta.is_dir() {
                stack.push(path);
            } else if name.to_ascii_lowercase().ends_with(".md") && meta.len() <= semsearch::MAX_FILE_BYTES {
                let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                out.push((rel, path, semsearch::stamp_of(&meta)));
                if out.len() > semsearch::MAX_FILES {
                    return out;
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn corpus(root: &Path) -> &'static Corpus {
    Corpus::of(root, scan_notes, semsearch::chunk_note, RESCAN)
}

/// The text of a file with `\r\n` made `\n`, and whether it had `\r\n`.
fn read_text(path: &Path) -> std::io::Result<(String, bool)> {
    let b = std::fs::read(path)?;
    let s = String::from_utf8_lossy(&b).to_string();
    let crlf = s.contains("\r\n");
    Ok((if crlf { s.replace("\r\n", "\n") } else { s }, crlf))
}

/// What a write must not overwrite unseen: the file's modified time and length when it was read.
fn version(path: &Path) -> Option<(SystemTime, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

/// `content` written to `path` whole or not at all: a temporary file beside it, renamed over it (tried again for a while: another program may have it open for a moment).
fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("could not make the folder {}: {e}", d.display()))?;
    }
    let name = path.file_name().map_or_else(|| "note".into(), |n| n.to_string_lossy().to_string());
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, content).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    let mut last = String::new();
    for _ in 0..20 {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                last = e.to_string();
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(format!("could not replace {}: {last}", path.display()))
}

/// Notes are written one at a time in this process.
static WRITING: Mutex<()> = Mutex::new(());

/// The local time as `2026-11-20T14:03` (Obsidian's date-and-time property).
pub fn now_stamp() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct SystemTimeW {
            year: u16,
            month: u16,
            dow: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            ms: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLocalTime(t: *mut SystemTimeW);
        }
        let mut t = SystemTimeW::default();
        // SAFETY: fills the struct it is given
        unsafe { GetLocalTime(&mut t) };
        format!("{:04}-{:02}-{:02}T{:02}:{:02}", t.year, t.month, t.day, t.hour, t.minute)
    }
    #[cfg(not(windows))]
    {
        let secs = SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
        let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
        // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = yoe + era * 400 + i64::from(m <= 2);
        format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}", rem / 3600, rem % 3600 / 60)
    }
}

/// A note's front matter (the `---` lines at its top, both included, with the line break after them) and the rest.
fn split_front(text: &str) -> (&str, &str) {
    if let Some(rest) = text.strip_prefix("---\n") {
        let mut at = 4;
        for line in rest.split_inclusive('\n') {
            at += line.len();
            if line.trim_end() == "---" {
                return (&text[..at], &text[at..]);
            }
        }
    }
    ("", text)
}

/// Front matter with `key: value` set (the line replaced, or added before the closing `---`); a note without front matter gets one.
fn set_front(front: &str, key: &str, value: &str) -> String {
    if front.is_empty() {
        return format!("---\n{key}: {value}\n---\n");
    }
    let mut lines: Vec<String> = front.lines().map(str::to_string).collect();
    let prefix = format!("{key}:");
    if let Some(l) = lines.iter_mut().skip(1).find(|l| l.starts_with(&prefix)) {
        *l = format!("{key}: {value}");
    } else {
        let close = lines.len() - 1;
        lines.insert(close, format!("{key}: {value}"));
    }
    lines.join("\n") + "\n"
}

/// The targets of the `[[links]]` in a text (without alias and heading), in order, each once.
pub fn links(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("[[") {
        rest = &rest[i + 2..];
        let Some(j) = rest.find("]]") else { break };
        let inner = &rest[..j];
        rest = &rest[j + 2..];
        if inner.contains('\n') {
            continue;
        }
        let t = inner.split(['|', '#']).next().unwrap_or("").trim();
        if !t.is_empty() && !out.iter().any(|o| o.eq_ignore_ascii_case(t)) {
            out.push(t.to_string());
        }
    }
    out
}

/// Whether link target `target` names the note `rel` (by its name, or by its path, with or without `.md`).
fn link_names(target: &str, rel: &str) -> bool {
    let t = target.trim().trim_start_matches('/').replace('\\', "/");
    let t = t.strip_suffix(".md").unwrap_or(&t).to_lowercase();
    let r = rel.strip_suffix(".md").unwrap_or(rel).to_lowercase();
    if t.contains('/') {
        r == t || r.ends_with(&format!("/{t}"))
    } else {
        stem(rel).to_lowercase() == t
    }
}

// ---- finding a note

enum Found {
    Note(String),
    Folder(String),
}

/// A note (or folder) for reading: `raw` as given (under the project's folder first, then from the vault's top), else a note of that name anywhere in the vault (the one in
/// the project's folder first, then the shortest path).  The answer is spelled as on the disk.
fn find(root: &Path, folder: &str, raw: &str) -> Result<Found, String> {
    let (top, parts) = parse(root, raw)?;
    if parts.is_empty() {
        return Ok(Found::Folder(if top { String::new() } else { folder.to_string() }));
    }
    let joined = parts.join("/");
    let mut tries: Vec<String> = Vec::new();
    if !top {
        tries.push(format!("{folder}/{joined}"));
    }
    tries.push(joined.clone());
    for t in &tries {
        let as_note = note_path(&t.split('/').map(str::to_string).collect::<Vec<_>>())?;
        if root.join(&as_note).is_file() {
            return Ok(Found::Note(on_disk(root, &as_note).unwrap_or(as_note)));
        }
        if root.join(t).is_dir() {
            return Ok(Found::Folder(on_disk(root, t).unwrap_or_else(|| t.clone())));
        }
    }
    // by name anywhere
    let want = note_path(&parts)?;
    let notes = scan_notes(root);
    let mut hits: Vec<&String> = notes.iter().map(|n| &n.0).filter(|r| link_names(&want, r)).collect();
    hits.sort_by_key(|r| (!r.to_lowercase().starts_with(&format!("{}/", folder.to_lowercase())), r.len(), (*r).clone()));
    if let Some(h) = hits.first() {
        return Ok(Found::Note((*h).clone()));
    }
    Err(not_found(&notes, &want))
}

/// No such note: say so, with the notes whose names are closest (a shared word, or one name inside the other).
fn not_found(notes: &[(String, PathBuf, (u64, u64))], want: &str) -> String {
    let w = stem(want).to_lowercase();
    let words: Vec<String> = w.split(|c: char| !c.is_alphanumeric()).filter(|x| x.len() > 2).map(str::to_string).collect();
    let mut close: Vec<(usize, &String)> = notes
        .iter()
        .map(|n| {
            let s = stem(&n.0).to_lowercase();
            let shared = words.iter().filter(|x| s.contains(x.as_str())).count();
            let inside = (s.contains(&w) || (!s.is_empty() && w.contains(&s))) as usize;
            (shared + 2 * inside, &n.0)
        })
        .filter(|(sc, _)| *sc > 0)
        .collect();
    close.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.len().cmp(&b.1.len())));
    let names: Vec<&str> = close.iter().take(5).map(|(_, r)| r.as_str()).collect();
    if names.is_empty() {
        format!("there is no note {want} in the vault (list the notes with note_read and no path, or find one with note_search)")
    } else {
        format!("there is no note {want} in the vault; the closest: {} (or list the notes with note_read and no path)", names.join(", "))
    }
}

// ---- the tools

/// What `note_write` did: its answer, and the note's path and text for the index (None when it was deleted).
pub struct Written {
    pub message: String,
    pub rel: String,
    pub text: Option<String>,
}

/// `note_write`: `path`; `mode` replace (default) | append | delete; `text`; `find` (the passage of the note that `text` replaces).
pub fn write(root: &Path, folder: &str, args: &Value) -> Result<Written, String> {
    let raw = args.get("path").and_then(Value::as_str).unwrap_or("").trim();
    if raw.is_empty() {
        // the pinned-notes tool's words here mean the wrong tool was picked (STATUS 249)
        let pinned = ["replace", "with", "append", "remove"].iter().any(|k| args.get(*k).is_some());
        let hint = if pinned { "; to change your pinned notes use the notes tool instead (notes replace=... with=..., or notes append=...)" } else { "" };
        return Err(format!("give the note's name (path), for example \"build plan\" or \"RSI/build plan\"{hint}"));
    }
    let text = args.get("text").and_then(Value::as_str).map(|t| t.replace("\r\n", "\n"));
    let find_text = args.get("find").and_then(Value::as_str).map(|t| t.replace("\r\n", "\n")).filter(|t| !t.is_empty());
    let mode = args.get("mode").and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
    let mode = match mode.as_str() {
        "" | "replace" | "write" | "overwrite" | "create" => if find_text.is_some() { "edit" } else { "replace" },
        "append" | "add" => "append",
        "delete" | "remove" | "trash" => "delete",
        "edit" => "edit",
        m => return Err(format!("mode {m} is not one of replace, append, delete (or give find and text to change one passage)")),
    };
    if mode == "edit" && find_text.is_none() {
        return Err("to change one passage give find (the exact text now in the note) and text (what replaces it)".into());
    }
    if mode != "delete" && text.is_none() {
        return Err("give the note's text (text)".into());
    }
    let (top, parts) = parse(root, raw)?;
    let direct = {
        let mut p = parts.clone();
        if !top {
            // a path whose first folder is a folder of the vault starts at the top; anything else is in the project's folder
            let first_is_top_folder = p.len() > 1
                && (p[0].eq_ignore_ascii_case(folder) || p[0].eq_ignore_ascii_case(DEFAULT_FOLDER) || on_disk(root, &p[0]).is_some_and(|d| root.join(&d).is_dir()));
            if !first_is_top_folder {
                p.insert(0, folder.to_string());
            }
        }
        note_path(&p)?
    };
    let _w = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    // an append, a change or a delete is of a note that is there: the one named, else one of that name anywhere
    let rel = match on_disk(root, &direct) {
        Some(r) => r,
        None if mode != "replace" => match find(root, folder, raw) {
            Ok(Found::Note(r)) => r,
            _ if mode == "append" => direct,
            Ok(Found::Folder(f)) => return Err(format!("{f} is a folder of the vault, not a note")),
            Err(e) => return Err(e),
        },
        None => direct,
    };
    let path = root.join(&rel);
    if path.is_dir() {
        return Err(format!("{rel} is a folder of the vault, not a note"));
    }
    if mode == "delete" {
        if !path.is_file() {
            return Err(format!("there is no note {rel} to delete"));
        }
        let flat = rel.replace('/', " - ");
        let trash = root.join(TRASH);
        let mut dest = trash.join(&flat);
        let mut n = 2;
        while dest.exists() {
            dest = trash.join(format!("{} ({n}).md", stem(&flat)));
            n += 1;
        }
        std::fs::create_dir_all(&trash).map_err(|e| format!("could not make {}: {e}", trash.display()))?;
        std::fs::rename(&path, &dest).map_err(|e| format!("could not move {rel} to the trash: {e}"))?;
        return Ok(Written { message: format!("Moved {rel} to the vault's trash ({TRASH}/{}).", dest.file_name().unwrap_or_default().to_string_lossy()), rel, text: None });
    }
    let text = text.unwrap_or_default();
    let now = now_stamp();
    // read, change, write; when the file changed on disk in between (the user saving it in Obsidian), again from what is there now
    for _attempt in 0..3 {
        let before = version(&path);
        let (old, crlf) = match before {
            Some(_) => read_text(&path).map_err(|e| format!("could not read {rel}: {e}"))?,
            None => (String::new(), false),
        };
        let exists = before.is_some();
        let (front, body) = split_front(&old);
        let (front, body, done) = match mode {
            "replace" => {
                let (tf, tb) = split_front(&text);
                // the note's own front matter is kept (the user may have added properties) unless the text brings one
                let f = if !tf.is_empty() { tf.to_string() } else { front.to_string() };
                (f, tb.trim_end().to_string(), if exists { "Replaced" } else { "Created" })
            }
            "append" => {
                let b = body.trim_end();
                let add = text.trim_end();
                let joined = if b.is_empty() { add.to_string() } else { format!("{b}\n{add}") };
                (front.to_string(), joined, if exists { "Appended to" } else { "Created" })
            }
            _ => {
                let f = find_text.as_deref().unwrap_or("");
                let n = old.matches(f).count();
                if n == 0 {
                    return Err(format!("the text to find is not in {rel} (it may have changed: read it again with note_read path=\"{rel}\")"));
                }
                if n > 1 {
                    return Err(format!("the text to find occurs {n} times in {rel}: give a longer piece of it, so it names one place"));
                }
                let changed = old.replacen(f, &text, 1);
                let (cf, cb) = split_front(&changed);
                (cf.to_string(), cb.trim_end().to_string(), "Changed")
            }
        };
        let mut front = front;
        if !exists && !front.contains("\ncreated:") {
            front = set_front(&front, "created", &now);
        }
        front = set_front(&front, "updated", &now);
        let full = format!("{front}{body}\n");
        let chars = full.chars().count();
        if chars > MAX_NOTE_CHARS {
            return Err(format!(
                "{rel} would be {chars} characters, the limit for one note is {MAX_NOTE_CHARS}: split it into several notes and link them with [[note name]]"
            ));
        }
        if version(&path) != before {
            continue; // changed under us: read again
        }
        let on_disk_text = if crlf { full.replace('\n', "\r\n") } else { full.clone() };
        write_atomic(&path, &on_disk_text)?;
        let lines = full.lines().count();
        let mut message = format!("{done} note {rel} ({lines} lines, {chars} characters). Link to it with [[{}]].", stem(&rel));
        // links to notes that are not there yet: said, not refused (Obsidian allows them; they may be written next)
        let all = scan_notes(root);
        let missing: Vec<String> = links(&text).into_iter().filter(|t| !all.iter().any(|n| link_names(t, &n.0))).take(8).map(|t| format!("[[{t}]]")).collect();
        if !missing.is_empty() {
            message.push_str(&format!(" (links to notes that do not exist yet: {})", missing.join(", ")));
        }
        return Ok(Written { message, rel, text: Some(full) });
    }
    Err(format!("{rel} kept changing on disk while it was being written (another program is writing it): try again"))
}

/// The first heading of a note, else its first line of text (for the list).
fn title_of(path: &Path) -> String {
    let Ok((t, _)) = read_text(path) else { return String::new() };
    let (_, body) = split_front(&t);
    let line = body.lines().map(str::trim).find(|l| l.starts_with('#') && !l.starts_with("#[")).or_else(|| body.lines().map(str::trim).find(|l| !l.is_empty())).unwrap_or("");
    let line = line.trim_start_matches('#').trim();
    if line.chars().count() > 80 {
        line.chars().take(79).collect::<String>() + "\u{2026}"
    } else {
        line.to_string()
    }
}

fn when(path: &Path) -> String {
    let Ok(m) = std::fs::metadata(path).and_then(|m| m.modified()) else { return String::new() };
    let age = SystemTime::now().duration_since(m).unwrap_or_default().as_secs();
    match age {
        0..=59 => "just now".into(),
        60..=3599 => format!("{} min ago", age / 60),
        3600..=86_399 => format!("{} h ago", age / 3600),
        _ => format!("{} days ago", age / 86_400),
    }
}

/// The notes of a folder (`""`: the vault's top: its folders and notes), newest first.
fn list(root: &Path, dir: &str) -> String {
    let notes = scan_notes(root);
    if notes.is_empty() {
        return format!(
            "The notes vault ({}) has no notes yet. Write one with note_write path=\"name\" text=\"...\".",
            root.display()
        );
    }
    let prefix = if dir.is_empty() { String::new() } else { format!("{}/", dir.to_lowercase()) };
    let mut mine: Vec<&(String, PathBuf, (u64, u64))> = notes.iter().filter(|n| n.0.to_lowercase().starts_with(&prefix)).collect();
    mine.sort_by(|a, b| b.2 .0.cmp(&a.2 .0).then(a.0.cmp(&b.0)));
    let mut out = String::new();
    let label = if dir.is_empty() { "the vault".to_string() } else { dir.to_string() };
    if mine.is_empty() {
        out.push_str(&format!("No notes in {label} yet.\n"));
    } else {
        out.push_str(&format!("Notes in {label} ({}, newest first):\n", mine.len()));
        for n in mine.iter().take(LIST_MAX) {
            let t = title_of(&n.1);
            out.push_str(&format!("- {} \u{b7} {} \u{b7} {} chars{}\n", n.0, when(&n.1), n.2 .1, if t.is_empty() { String::new() } else { format!(" \u{b7} {t}") }));
        }
        if mine.len() > LIST_MAX {
            out.push_str(&format!("({} more: find them with note_search)\n", mine.len() - LIST_MAX));
        }
    }
    // the other folders at the top, with how many notes each holds
    let mut folders: Vec<(String, usize)> = Vec::new();
    for n in &notes {
        if let Some((top, _)) = n.0.split_once('/') {
            if !dir.eq_ignore_ascii_case(top) {
                match folders.iter_mut().find(|f| f.0 == top) {
                    Some(f) => f.1 += 1,
                    None => folders.push((top.to_string(), 1)),
                }
            }
        }
    }
    if !folders.is_empty() {
        let names: Vec<String> = folders.iter().take(30).map(|(f, c)| format!("{f} ({c})")).collect();
        out.push_str(&format!("Other folders: {}\n", names.join(", ")));
    }
    out.push_str("(read one with note_read path=...; search them all with note_search)");
    out
}

/// `note_read`: `path` (a note, a folder, `/` for the top, or nothing for the project's folder), `start` / `end` (lines, 200 from `start` by default).
pub fn read(root: &Path, folder: &str, args: &Value) -> Result<String, String> {
    let raw = args.get("path").and_then(Value::as_str).unwrap_or("").trim();
    if !root.is_dir() {
        return Ok(list(root, ""));
    }
    let rel = match find(root, folder, raw)? {
        Found::Folder(f) => return Ok(list(root, &f)),
        Found::Note(r) => r,
    };
    let path = root.join(&rel);
    let (text, _) = read_text(&path).map_err(|e| format!("could not read {rel}: {e}"))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let start = args.get("start").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
    let end = args.get("end").and_then(Value::as_u64).map_or(start + READ_LINES - 1, |e| e as usize);
    let s = start.min(total.max(1));
    let e = end.min(total).max(s);
    let mut out = format!("{rel} (lines {s}-{e} of {total}, changed {}):\n", when(&path));
    let mut size = out.len();
    let mut last = s.saturating_sub(1);
    for i in s..=e.min(total) {
        let l = format!("{i:>5}| {}\n", lines[i - 1]);
        if size + l.len() > OUT_CLIP {
            break;
        }
        size += l.len();
        out.push_str(&l);
        last = i;
    }
    if last < total {
        out.push_str(&format!("(more: note_read path=\"{rel}\" start={})\n", last + 1));
    }
    let outgoing = links(&text);
    if !outgoing.is_empty() {
        let shown: Vec<String> = outgoing.iter().take(20).map(|l| format!("[[{l}]]")).collect();
        out.push_str(&format!("Links to: {}\n", shown.join(", ")));
    }
    let notes = scan_notes(root);
    if notes.len() <= BACKLINK_MAX_NOTES {
        let back: Vec<String> = notes
            .iter()
            .filter(|n| n.0 != rel)
            .filter(|n| read_text(&n.1).is_ok_and(|(t, _)| t.contains("[[") && links(&t).iter().any(|l| link_names(l, &rel))))
            .take(20)
            .map(|n| n.0.clone())
            .collect();
        if !back.is_empty() {
            out.push_str(&format!("Linked from: {}\n", back.join(", ")));
        }
    }
    Ok(out.trim_end().to_string())
}

/// `note_search`: `query`, `max_results` (default 6), `folder` (only the notes under it).
pub fn search(root: &Path, folder: &str, args: &Value) -> Result<String, String> {
    let query = args.get("query").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if query.is_empty() {
        return Err("give what to search for (query)".into());
    }
    if !root.is_dir() {
        return Ok(format!("The notes vault ({}) has no notes yet.", root.display()));
    }
    let k = args.get("max_results").and_then(Value::as_u64).unwrap_or(6).clamp(1, 15) as usize;
    let under = match args.get("folder").and_then(Value::as_str).map(str::trim).filter(|f| !f.is_empty()) {
        None => None,
        Some(f) => match find(root, folder, f) {
            Ok(Found::Folder(d)) if d.is_empty() => None,
            Ok(Found::Folder(d)) => Some(format!("{d}/")),
            Ok(Found::Note(n)) => Some(n),
            Err(_) => return Err(format!("there is no folder {f} in the vault")),
        },
    };
    let (emb, _) = semsearch::embedder();
    let c = corpus(root);
    c.refresh(emb, 10, 3);
    // the whole vault, the chat's project folder first when it matches about as well (not `General`: a chat outside a project is in no project, and the
    // catch-all folder outranked the vault's other notes, its Memory among them: STATUS 189); one hit a note
    let prefer = format!("{folder}/");
    let prefer = (folder != DEFAULT_FOLDER).then_some(prefer.as_str());
    Ok(c.answer(emb, &query, k, under.as_deref(), NOTE_HINT, Rank { prefer, one_per_source: true, ..Rank::default() }))
}

/// The three tools for the project of the request (`with_project`), in the vault (`root()`).  A note written goes into the search index at once.
pub fn run(name: &str, args: &Value) -> Result<String, String> {
    let root = root();
    let project = PROJECT.with(|p| p.borrow().clone());
    let folder = folder_for_project(project.as_deref());
    match name {
        "note_write" => {
            let w = write(&root, &folder, args)?;
            let c = corpus(&root);
            match (&w.text, std::fs::metadata(root.join(&w.rel))) {
                (Some(t), Ok(m)) => c.upsert(&w.rel, t, semsearch::stamp_of(&m), semsearch::embedder().0),
                _ => c.remove(&w.rel),
            }
            Ok(w.message)
        }
        "note_read" => read(&root, &folder, args),
        "note_search" => search(&root, &folder, args),
        other => Err(format!("unknown vault tool {other}")),
    }
}

/// A project was renamed: its folder follows (when the old one is there and the new name is free).
pub fn rename_project(old_name: &str, new_name: &str) {
    if let Some((a, _)) = rename_folder(&root(), old_name, new_name) {
        // the old paths leave the index now (a search must not answer with them); the new ones come in with the next refresh
        corpus(&root()).remove_prefix(&format!("{a}/"));
    }
}

/// The folder of project `old_name` renamed to `new_name`'s under `root`: (old folder, new folder) when it was moved.  Not when there is no old folder, the
/// names make the same folder, or the new one is taken (a case-only change is made).
fn rename_folder(root: &Path, old_name: &str, new_name: &str) -> Option<(String, String)> {
    let (Some(a), Some(b)) = (clean_name(old_name), clean_name(new_name)) else { return None };
    if a == b {
        return None;
    }
    let (from, to) = (root.join(&a), root.join(&b));
    let case_only = a.eq_ignore_ascii_case(&b);
    let _w = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    (from.is_dir() && (case_only || !to.exists()) && std::fs::rename(&from, &to).is_ok()).then_some((a, b))
}

// ---- the memory notes (memory.rs) in the vault: a copy to read and search, and an archive for what memory has no room for

/// The vault's folder of the memory notes.
pub const MEMORY_FOLDER: &str = "Memory";

fn kind_heading(kind: &str) -> &'static str {
    match kind {
        "preference" => "Preferences",
        "project" => "Projects",
        "reference" => "References",
        _ => "About you",
    }
}

/// `Memory/Memory.md`: the notes (kind, text; newest first) under a heading a kind.
pub fn memory_markdown(notes: &[(String, String)]) -> String {
    let mut out = String::from("# Memory\n\nWhat ShadowZero remembers about you, at the start of every chat. This note is written from its memory: change the notes in Settings -> Memory (an edit here is replaced). Notes moved out when memory was full: [[Archive]].\n");
    for kind in ["user", "preference", "project", "reference"] {
        let rows: Vec<&(String, String)> = notes.iter().filter(|n| kind_heading(&n.0) == kind_heading(kind)).collect();
        if !rows.is_empty() {
            out.push_str(&format!("\n## {}\n", kind_heading(kind)));
            for (_, text) in rows {
                out.push_str(&format!("- {text}\n"));
            }
        }
    }
    out
}

fn write_memory_in(root: &Path, notes: &[(String, String)]) -> Result<(), String> {
    write(root, MEMORY_FOLDER, &json!({"path": format!("/{MEMORY_FOLDER}/Memory"), "text": memory_markdown(notes)})).map(|_| ())
}

fn archive_memory_in(root: &Path, kind: &str, text: &str) -> Result<(), String> {
    let line = format!("- ({}) {text} (moved here {})", kind_heading(kind).to_lowercase(), now_stamp());
    let path = format!("/{MEMORY_FOLDER}/Archive");
    if !root.join(MEMORY_FOLDER).join("Archive.md").is_file() {
        let head = format!("# Memory archive\n\nNotes ShadowZero's memory had no room for (it keeps {} at most), oldest first. They are not read at the start of a chat; note_search finds them. Back to [[Memory]].\n\n{line}", crate::memory::MAX_NOTES);
        return write(root, MEMORY_FOLDER, &json!({"path": path, "text": head})).map(|_| ());
    }
    write(root, MEMORY_FOLDER, &json!({"path": path, "text": line, "mode": "append"})).map(|_| ())
}

/// The vault's copy of the memory notes, rewritten (nothing when the vault is off; a failure is only logged: memory itself is saved).
pub fn mirror_memory(notes: &[(String, String)]) {
    if enabled() {
        if let Err(e) = write_memory_in(&root(), notes) {
            eprintln!("vault: could not write {MEMORY_FOLDER}/Memory.md: {e}");
        }
    }
}

/// A memory note moved to the vault's archive; false when the vault is off or the write failed (the caller then refuses the new note, as before).
pub fn archive_memory(kind: &str, text: &str) -> bool {
    enabled() && archive_memory_in(&root(), kind, text).map_err(|e| eprintln!("vault: could not archive a memory note: {e}")).is_ok()
}

/// For the page (Settings): where the vault is, whether it is on, how many notes it holds.
pub fn info() -> Value {
    let root = root();
    json!({
        "enabled": enabled(),
        "root": root.to_string_lossy(),
        "notes": if root.is_dir() { scan_notes(&root).len() } else { 0 },
    })
}

/// The tools' schemas (offered when the vault is on).
pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "note_write",
            "description": "Write a note in the notes vault: markdown files kept across chats (the user can open them in Obsidian). Use it for anything longer or lasting: plans, findings, decisions, how-tos, what you learned. A bare name goes in this project's folder. mode replace (default) writes the whole note, append adds text at its end, delete moves it to the trash; with find, that exact passage of the note is replaced by text. Link notes with [[note name]].",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "The note's name, e.g. build plan, or a folder and name, e.g. RSI/build plan (.md is added)" },
                    "text": { "type": "string", "description": "The note's text (markdown), the text to append, or the replacement for find" },
                    "mode": { "type": "string", "description": "replace (default), append or delete" },
                    "find": { "type": "string", "description": "An exact passage now in the note, replaced by text (to change one part of a long note)" }
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "note_read",
            "description": "Read a note of the notes vault by name or path (a bare name is found anywhere in the vault) with line numbers, its [[links]] and the notes that link to it. Without a path: the list of this project's notes, newest first; path / lists the whole vault.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "The note's name or path; a folder or / for a list; empty for this project's notes" },
                    "start": { "type": "integer", "description": "First line (1-indexed)" },
                    "end": { "type": "integer", "description": "Last line (inclusive; 200 lines from start by default)" }
                }
            }
        }),
        json!({
            "name": "note_search",
            "description": "Search all the notes of the notes vault by keywords and by meaning together: the best matching pieces, with the note and the line.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "What you are looking for, in words" },
                    "max_results": { "type": "integer", "description": "How many pieces (default 6, at most 15)" },
                    "folder": { "type": "string", "description": "Only the notes under this folder of the vault" }
                },
                "required": ["query"]
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// An empty vault of its own for each test (they run in parallel), removed when the test ends.
    struct TestVault(PathBuf);
    impl std::ops::Deref for TestVault {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TestVault {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn vault() -> TestVault {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("sz-vault-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        TestVault(d)
    }

    fn w(root: &Path, folder: &str, args: Value) -> Result<String, String> {
        write(root, folder, &args).map(|x| x.message)
    }

    fn body(root: &Path, rel: &str) -> String {
        std::fs::read_to_string(root.join(rel)).unwrap()
    }

    #[test]
    fn a_write_with_no_path_names_the_notes_tool_when_its_words_were_used() {
        let nowhere = Path::new("unused");
        let e = w(nowhere, "P", json!({"replace": "a", "with": "b"})).unwrap_err();
        assert!(e.contains("(path)") && e.contains("use the notes tool"), "{e}");
        let e = w(nowhere, "P", json!({"text": "a"})).unwrap_err();
        assert!(e.contains("(path)") && !e.contains("notes tool"), "{e}");
    }

    #[test]
    fn names_are_made_safe_for_windows_and_for_links() {
        assert_eq!(clean_name("build: plan?").as_deref(), Some("build plan"));
        assert_eq!(clean_name("  a#b^c[d]e|f  ").as_deref(), Some("a b c d e f"));
        assert_eq!(clean_name(".obsidian").as_deref(), Some("obsidian"));
        assert_eq!(clean_name("notes...").as_deref(), Some("notes"));
        assert_eq!(clean_name("CON").as_deref(), Some("CON_"));
        assert_eq!(clean_name("com1.md").as_deref(), Some("com1.md_"));
        assert_eq!(clean_name("COM10").as_deref(), Some("COM10"));
        assert_eq!(clean_name("???"), None);
        assert_eq!(clean_name(&"x".repeat(300)).map(|s| s.chars().count()), Some(MAX_NAME_CHARS));
        assert_eq!(folder_for_project(Some("ShadowZero apk")), "ShadowZero apk");
        assert_eq!(folder_for_project(None), DEFAULT_FOLDER);
        assert_eq!(folder_for_project(Some(" / ")), DEFAULT_FOLDER);
    }

    #[test]
    fn links_and_paths_are_parsed_and_escapes_refused() {
        let root = vault();
        assert_eq!(parse(&root, "[[build plan|the plan]]").unwrap(), (false, vec!["build plan".to_string()]));
        assert_eq!(parse(&root, "RSI/build plan#Step 2").unwrap(), (false, vec!["RSI".to_string(), "build plan".to_string()]));
        assert!(parse(&root, "/General/x").unwrap().0);
        assert!(parse(&root, "../secrets").is_err());
        assert!(parse(&root, "a/../../b").is_err());
        assert!(parse(&root, "C:/Windows/system32/x").is_err());
        let inside = format!("{}/RSI/plan.md", root.display());
        assert_eq!(parse(&root, &inside).unwrap(), (true, vec!["RSI".to_string(), "plan.md".to_string()]));
        assert_eq!(stem("RSI/plan.md"), "plan");
        assert_eq!(stem("\u{e9}.md"), "\u{e9}");
        assert_eq!(stem("\u{fc}"), "\u{fc}");
        assert_eq!(links("see [[a]], [[b|B]] and [[c#h]] and [[A]]"), vec!["a", "b", "c"]);
        assert!(link_names("plan", "RSI/plan.md") && link_names("RSI/plan", "RSI/plan.md") && !link_names("plan", "RSI/planning.md"));
    }

    #[test]
    fn a_note_is_written_in_the_projects_folder_with_its_front_matter_and_read_back() {
        let root = vault();
        let m = w(&root, "RSI", json!({"path": "build plan", "text": "# Build plan\n1. read the eval\n2. write [[kernels]]"})).unwrap();
        assert!(m.starts_with("Created note RSI/build plan.md"), "{m}");
        assert!(m.contains("[[build plan]]") && m.contains("do not exist yet: [[kernels]]"), "{m}");
        let t = body(&root, "RSI/build plan.md");
        assert!(t.starts_with("---\ncreated: ") && t.contains("\nupdated: ") && t.ends_with("2. write [[kernels]]\n"), "{t}");
        let r = read(&root, "RSI", &json!({"path": "build plan"})).unwrap();
        assert!(r.starts_with("RSI/build plan.md (lines 1-7 of 7") && r.contains("    6| 1. read the eval") && r.contains("Links to: [[kernels]]"), "{r}");
        // the project's list, and the top
        let l = read(&root, "RSI", &json!({})).unwrap();
        assert!(l.starts_with("Notes in RSI (1, newest first):\n- RSI/build plan.md") && l.contains("Build plan"), "{l}");
        let top = read(&root, "General", &json!({"path": "/"})).unwrap();
        assert!(top.contains("RSI/build plan.md"), "{top}");
        // a path that starts with the project's folder is not put in it twice; one that starts with another folder of the vault starts at the top
        assert!(w(&root, "RSI", json!({"path": "RSI/design", "text": "x"})).unwrap().contains("RSI/design.md"));
        assert!(w(&root, "Other", json!({"path": "RSI/more", "text": "x"})).unwrap().contains("RSI/more.md"));
        assert!(w(&root, "RSI", json!({"path": "General/inbox", "text": "x"})).unwrap().contains("General/inbox.md"));
        assert!(w(&root, "RSI", json!({"path": "sub/deep", "text": "x"})).unwrap().contains("RSI/sub/deep.md"));
    }

    #[test]
    fn append_change_and_replace_keep_what_they_should() {
        let root = vault();
        assert!(w(&root, "P", json!({"path": "log", "text": "one", "mode": "append"})).unwrap().starts_with("Created note P/log.md"));
        assert!(w(&root, "P", json!({"path": "log", "text": "two\n", "mode": "append"})).unwrap().starts_with("Appended to note P/log.md"));
        assert!(body(&root, "P/log.md").ends_with("\none\ntwo\n"));
        // one passage changed; a passage that is not there or is there twice is refused
        assert!(w(&root, "P", json!({"path": "log", "find": "two", "text": "TWO"})).unwrap().starts_with("Changed note P/log.md"));
        assert!(body(&root, "P/log.md").ends_with("\none\nTWO\n"));
        assert!(w(&root, "P", json!({"path": "log", "find": "three", "text": "x"})).unwrap_err().contains("not in P/log.md"));
        w(&root, "P", json!({"path": "log", "text": "a", "mode": "append"})).unwrap();
        w(&root, "P", json!({"path": "log", "text": "a", "mode": "append"})).unwrap();
        assert!(w(&root, "P", json!({"path": "log", "find": "a\n", "text": "b\n"})).unwrap_err().contains("occurs 2 times"));
        // the user's own properties survive a replace; created stays, updated changes
        let before = body(&root, "P/log.md");
        let created = before.lines().find(|l| l.starts_with("created:")).unwrap().to_string();
        std::fs::write(root.join("P/log.md"), before.replacen("---\n", "---\ntags: [rsi]\n", 1)).unwrap();
        w(&root, "P", json!({"path": "log", "text": "fresh"})).unwrap();
        let after = body(&root, "P/log.md");
        assert!(after.contains("tags: [rsi]") && after.contains(&created) && after.ends_with("---\nfresh\n"), "{after}");
        // case: the note keeps its spelling on the disk
        w(&root, "P", json!({"path": "LOG", "text": "upper", "mode": "append"})).unwrap();
        assert!(scan_notes(&root).iter().any(|n| n.0 == "P/log.md") && body(&root, "P/log.md").ends_with("fresh\nupper\n"));
        // errors that say what to give
        assert!(w(&root, "P", json!({"text": "x"})).unwrap_err().contains("path"));
        assert!(w(&root, "P", json!({"path": "x"})).unwrap_err().contains("text"));
        assert!(w(&root, "P", json!({"path": "x", "text": "y", "mode": "explode"})).unwrap_err().contains("replace, append, delete"));
        let big = "z".repeat(MAX_NOTE_CHARS + 1);
        assert!(w(&root, "P", json!({"path": "huge", "text": big})).unwrap_err().contains("split it into several notes"));
        assert!(!root.join("P/huge.md").exists());
    }

    #[test]
    fn a_note_written_elsewhere_keeps_its_line_endings() {
        let root = vault();
        std::fs::create_dir_all(root.join("P")).unwrap();
        std::fs::write(root.join("P/win.md"), "line one\r\nline two\r\n").unwrap();
        w(&root, "P", json!({"path": "win", "text": "line three", "mode": "append"})).unwrap();
        let t = body(&root, "P/win.md");
        assert!(!t.replace("\r\n", "").contains('\n') && t.ends_with("line two\r\nline three\r\n"), "{t:?}");
    }

    #[test]
    fn names_are_found_anywhere_and_misses_name_the_closest() {
        let root = vault();
        w(&root, "Alpha", json!({"path": "kernel notes", "text": "fused moe"})).unwrap();
        w(&root, "Beta", json!({"path": "other", "text": "x"})).unwrap();
        let r = read(&root, "Beta", &json!({"path": "[[Kernel Notes]]"})).unwrap();
        assert!(r.starts_with("Alpha/kernel notes.md"), "{r}");
        // an append by bare name goes to the note that is there, not a new one in this project
        w(&root, "Beta", json!({"path": "kernel notes", "text": "more", "mode": "append"})).unwrap();
        assert!(body(&root, "Alpha/kernel notes.md").ends_with("fused moe\nmore\n") && !root.join("Beta/kernel notes.md").exists());
        let e = read(&root, "Beta", &json!({"path": "kernel"})).unwrap_err();
        assert!(e.contains("closest: Alpha/kernel notes.md"), "{e}");
        assert!(read(&root, "Beta", &json!({"path": "zzz"})).unwrap_err().contains("note_read and no path"));
    }

    #[test]
    fn a_deleted_note_goes_to_the_trash_and_out_of_the_list() {
        let root = vault();
        w(&root, "P", json!({"path": "old", "text": "x"})).unwrap();
        let m = w(&root, "P", json!({"path": "old", "mode": "delete"})).unwrap();
        assert!(m.starts_with("Moved P/old.md to the vault's trash"), "{m}");
        assert!(root.join(".trash/P - old.md").is_file() && !root.join("P/old.md").exists());
        assert!(scan_notes(&root).is_empty());
        // a second note of the same name in the trash does not overwrite the first
        w(&root, "P", json!({"path": "old", "text": "z"})).unwrap();
        w(&root, "P", json!({"path": "old", "mode": "delete"})).unwrap();
        assert!(root.join(".trash/P - old (2).md").is_file());
        assert!(w(&root, "P", json!({"path": "gone", "mode": "delete"})).is_err());
    }

    #[test]
    fn a_note_says_which_notes_link_to_it() {
        let root = vault();
        w(&root, "P", json!({"path": "hub", "text": "the plan"})).unwrap();
        w(&root, "P", json!({"path": "a", "text": "see [[hub]]"})).unwrap();
        w(&root, "Q", json!({"path": "b", "text": "see [[P/hub|the hub]]"})).unwrap();
        w(&root, "Q", json!({"path": "c", "text": "see [[hubcap]]"})).unwrap();
        let r = read(&root, "P", &json!({"path": "hub"})).unwrap();
        assert!(r.contains("Linked from: P/a.md, Q/b.md") && !r.contains("Q/c.md"), "{r}");
    }

    #[test]
    fn two_writers_at_once_lose_no_line() {
        let root = vault();
        let hs: Vec<_> = (0..2)
            .map(|k| {
                let root = root.to_path_buf();
                std::thread::spawn(move || {
                    for i in 0..40 {
                        write(&root, "P", &json!({"path": "shared", "text": format!("w{k} line {i}"), "mode": "append"})).unwrap();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        let t = body(&root, "P/shared.md");
        for k in 0..2 {
            for i in 0..40 {
                assert!(t.contains(&format!("w{k} line {i}\n")), "w{k} line {i} lost");
            }
        }
    }

    #[test]
    fn a_note_is_searchable_the_moment_it_is_written_and_an_outside_edit_after_a_rescan() {
        let root = vault();
        let cache = root.join(".idx.bin");
        let c: &'static Corpus = Box::leak(Box::new(Corpus::new(root.to_path_buf(), cache, scan_notes, semsearch::chunk_note, Duration::from_millis(0))));
        let none = semsearch::no_embedder();
        let wr = write(&root, "P", &json!({"path": "flash attention", "text": "the tiling of the softmax rows in shared memory"})).unwrap();
        let st = semsearch::stamp_of(&std::fs::metadata(root.join(&wr.rel)).unwrap());
        c.upsert(&wr.rel, wr.text.as_deref().unwrap(), st, none);
        let a = c.answer(none, "softmax tiling", 3, None, NOTE_HINT, Rank::default());
        assert!(a.starts_with("1. P/flash attention.md:"), "{a}");
        // written by the user (Obsidian), found after the next refresh
        std::fs::create_dir_all(root.join("Q")).unwrap();
        std::fs::write(root.join("Q/gardening.md"), "tomatoes need deep watering").unwrap();
        c.refresh(none, 10, 10);
        let a = c.answer(none, "watering tomatoes", 3, None, NOTE_HINT, Rank::default());
        assert!(a.starts_with("1. Q/gardening.md:"), "{a}");
        assert!(c.answer(none, "watering tomatoes", 3, Some("P/"), NOTE_HINT, Rank::default()).starts_with("nothing indexed matches"));
        // deleted: gone from the answers at once
        let d = write(&root, "Q", &json!({"path": "gardening", "mode": "delete"})).unwrap();
        c.remove(&d.rel);
        assert!(c.answer(none, "watering tomatoes", 3, None, NOTE_HINT, Rank::default()).starts_with("nothing indexed matches"));
    }

    #[test]
    fn a_renamed_projects_folder_follows_it_unless_the_name_is_taken() {
        let root = vault();
        w(&root, "Old name", json!({"path": "plan", "text": "x"})).unwrap();
        assert_eq!(rename_folder(&root, "Old name", "New: name"), Some(("Old name".into(), "New name".into())));
        assert!(root.join("New name/plan.md").is_file() && !root.join("Old name").exists());
        // taken: left where it is
        w(&root, "A", json!({"path": "a", "text": "x"})).unwrap();
        w(&root, "B", json!({"path": "b", "text": "x"})).unwrap();
        assert_eq!(rename_folder(&root, "A", "B"), None);
        assert!(root.join("A/a.md").is_file() && root.join("B/b.md").is_file());
        // no folder yet, the same folder: nothing to do; a change of case is made
        assert_eq!(rename_folder(&root, "Never used", "Other"), None);
        assert_eq!(rename_folder(&root, "B", "B?"), None);
        assert!(rename_folder(&root, "B", "b").is_some());
        assert!(scan_notes(&root).iter().any(|n| n.0 == "b/b.md"));
    }

    #[test]
    fn the_projects_folder_comes_first_when_it_matches_about_as_well_and_a_note_is_one_hit() {
        let root = vault();
        let none = semsearch::no_embedder();
        let c: &'static Corpus = Box::leak(Box::new(Corpus::new(root.to_path_buf(), root.join(".idx.bin"), scan_notes, semsearch::chunk_note, Duration::from_secs(3600))));
        let put = |folder: &str, name: &str, text: &str| {
            let wr = write(&root, folder, &json!({"path": name, "text": text})).unwrap();
            let st = semsearch::stamp_of(&std::fs::metadata(root.join(&wr.rel)).unwrap());
            c.upsert(&wr.rel, wr.text.as_deref().unwrap(), st, none);
        };
        put("General", "router bench", "the router picks the top ten experts of 512 for each token, measured on the bench");
        put("RSI", "moe", "the router picks the top ten experts for a token");
        // a long note: many chunks, one hit
        let long: String = (0..60).map(|i| format!("line {i}: the router and the experts again\n")).collect();
        put("Other", "long", &long);
        let first = |a: String| a.lines().next().unwrap_or("").to_string();
        let plain = c.answer(none, "router top ten experts token", 5, None, NOTE_HINT, Rank::default());
        let rsi = c.answer(none, "router top ten experts token", 5, None, NOTE_HINT, Rank { prefer: Some("RSI/"), one_per_source: true, ..Rank::default() });
        let gen = c.answer(none, "router top ten experts token", 5, None, NOTE_HINT, Rank { prefer: Some("General/"), one_per_source: true, ..Rank::default() });
        assert!(first(rsi.clone()).starts_with("1. RSI/moe.md:"), "{rsi}");
        assert!(first(gen).starts_with("1. General/router bench.md:"));
        assert_eq!(rsi.matches("Other/long.md").count(), 1, "one hit a note: {rsi}");
        assert!(plain.matches("Other/long.md").count() > 1, "without it a long note fills the answer: {plain}");
        // a far better match elsewhere still wins over the project's folder
        put("RSI", "unrelated", "gardening and tomatoes");
        let a = c.answer(none, "deep watering of tomatoes in the garden", 3, None, NOTE_HINT, Rank { prefer: Some("General/"), one_per_source: true, ..Rank::default() });
        assert!(first(a.clone()).starts_with("1. RSI/unrelated.md:"), "{a}");
    }

    #[test]
    fn the_memory_notes_are_copied_by_kind_and_the_archive_grows() {
        let root = vault();
        let notes = vec![("preference".to_string(), "short answers".to_string()), ("user".to_string(), "works in Rust".to_string()), ("odd".to_string(), "x".to_string())];
        write_memory_in(&root, &notes).unwrap();
        let m = body(&root, "Memory/Memory.md");
        assert!(m.contains("## About you\n- works in Rust\n- x\n") && m.contains("## Preferences\n- short answers\n") && !m.contains("## Projects"), "{m}");
        write_memory_in(&root, &notes[..1]).unwrap();
        assert!(!body(&root, "Memory/Memory.md").contains("works in Rust"), "rewritten, not appended");
        archive_memory_in(&root, "user", "first old fact").unwrap();
        archive_memory_in(&root, "project", "second old fact").unwrap();
        let a = body(&root, "Memory/Archive.md");
        assert!(a.contains("# Memory archive") && a.contains("- (about you) first old fact (moved here ") && a.contains("- (projects) second old fact"), "{a}");
        assert_eq!(a.matches("# Memory archive").count(), 1);
    }
}
