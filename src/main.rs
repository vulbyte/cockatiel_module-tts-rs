//! Cockatiel TTS module (Rust).
//!
//! An in-process module that renders chat messages into speech using a local
//! Piper VITS model via `sherpa-onnx`. It is the DEFAULT, zero-setup TTS path:
//! a single native binary (no Python, no torch, no pip). The model is a
//! self-contained `.tar.bz2` bundle (`.onnx` + `tokens.txt` + `espeak-ng-data`)
//! downloaded ONCE at startup into a module-local `voices/` directory — never on
//! the first message, so a slow first download can't stall a live chat render.
//!
//! For model families sherpa-onnx does not support, the optional Python module
//! (`tts-experimental-py`) remains the opt-in escape hatch.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use cockatiel_client::proto::container_for_engine::Payload as EnginePayload;
use cockatiel_client::proto::container_for_module::Payload as ModulePayload;
use cockatiel_client::proto::*;
use cockatiel_client::CockatielClient;
use futures_util::{SinkExt, StreamExt};
use prost::Message;
use serde::{Deserialize, Serialize};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsVitsModelConfig};
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::sync::Mutex as AsyncMutex;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tracing::{error, info, warn};
use tracing_subscriber::FmtSubscriber;

type WsWriteHalf = futures_util::stream::SplitSink<
    tokio_tungstenite::WebSocketStream<
        tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
    >,
    WsMessage,
>;

// ── config ────────────────────────────────────────────────────────────────

/// The module's editable settings, persisted under config.json's flat
/// `module_specific` object (the convention every module uses, so the TUI
/// renders them as editable fields).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
struct Config {
    /// The sherpa-onnx VITS model bundle name (a `vits-piper-*` tarball in the
    /// sherpa-onnx `tts-models` release), a full `.tar.bz2` URL, or a local
    /// unpacked directory path.
    model: String,
    /// Max chars of text rendered to speech per message (longer is truncated).
    max_chars: usize,
    /// Max audio bytes attached to a reply (larger output is dropped).
    max_audio_bytes: usize,
    /// Whether to also play the clip on this machine (for no-display setups).
    play_locally: bool,
    /// Output gain applied to rendered audio (0.0 = silent, 1.0 = full).
    #[serde(default = "default_volume")]
    volume: f32,
    /// Default speaking rate/speed (clamped 0.25..=4.0).
    #[serde(default = "default_rate", deserialize_with = "de_f32_or")]
    rate: f32,
    /// Default pitch (provider-specific; forwarded via the extra map).
    #[serde(default, deserialize_with = "de_opt_f32")]
    pitch: Option<f32>,
    /// Default prompt/instruction for LLM-capable TTS models (not spoken).
    prompt: String,
    /// The default voice/speaker id, keyed by the `v` flag alias (per the
    /// per-flag-defaults pattern). Blank/absent falls back to the module
    /// default (0). There is deliberately no separate `speaker_id` key — `v`
    /// IS the setting, so there is one place to change the default voice.
    #[serde(default, deserialize_with = "de_opt_i32")]
    v: Option<i32>,
    /// Reconnect backoff bounds (seconds), same shape as the Python module.
    reconnect_base_secs: u32,
    reconnect_max_secs: u32,
}

/// A JSON value (number or string — the config editor can write either) as an
/// i32, or `None` when unusable.
fn json_i32(v: &serde_json::Value) -> Option<i32> {
    match v {
        serde_json::Value::Number(n) => n.as_i64().map(|n| n as i32),
        serde_json::Value::String(s) => s.trim().parse::<i32>().ok(),
        _ => None,
    }
}

/// Deserialize a voice id that may be a JSON number OR a string, yielding `None`
/// for anything unusable so a stray value never fails the whole config parse.
fn de_opt_i32<'de, D>(d: D) -> Result<Option<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.as_ref().and_then(json_i32))
}

fn de_opt_f32<'de, D>(d: D) -> Result<Option<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.as_ref().and_then(json_f32))
}

fn de_f32_or_default<'de, D>(d: D, default: f32) -> Result<f32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(d)?;
    Ok(v.as_ref().and_then(json_f32).unwrap_or(default))
}

fn de_f32_or<'de, D>(d: D) -> Result<f32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    de_f32_or_default(d, default_rate())
}

/// A JSON value (number or numeric string) as a finite f32, else `None`.
fn json_f32(v: &serde_json::Value) -> Option<f32> {
    match v {
        serde_json::Value::Number(n) => n.as_f64().map(|f| f as f32).filter(|f| f.is_finite()),
        serde_json::Value::String(s) => s.trim().parse::<f32>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

fn default_volume() -> f32 {
    1.0
}

fn default_rate() -> f32 {
    1.0
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "vits-piper-en_US-lessac-medium".into(),
            max_chars: 1000,
            max_audio_bytes: 5 * 1024 * 1024,
            play_locally: false,
            volume: default_volume(),
            rate: default_rate(),
            pitch: None,
            prompt: String::new(),
            v: None,
            reconnect_base_secs: 1,
            reconnect_max_secs: 30,
        }
    }
}

/// The client's connection fields (ip/port/module_name/position/priority) live
/// at the TOP LEVEL of config.json, while the module's own settings live under
/// `module_specific` — see `CockatielConfig::load_or_create`. Read both.
fn load_config(path: &Path) -> (Config, serde_json::Value) {
    let data = std::fs::read_to_string(path).unwrap_or_default();
    let root: serde_json::Value =
        serde_json::from_str(&data).unwrap_or_else(|_| serde_json::json!({}));
    let specific = root
        .get("module_specific")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let mut config: Config = serde_json::from_value(specific.clone()).unwrap_or_default();
    // `v` is the ONLY default-voice key. On first load, migrate the legacy
    // `speaker_id` value (if present) into `v`; otherwise start at the module
    // default (0). Either way the legacy key is dropped from the file, so there
    // is exactly one place to set the default voice.
    let mut changed = false;
    if config.v.is_none() {
        config.v = Some(specific.get("speaker_id").and_then(json_i32).unwrap_or(0));
        changed = true;
    }
    if specific.get("speaker_id").is_some() {
        changed = true;
    }
    if changed {
        write_config(path, config.v.unwrap_or(0));
    }
    (config, serde_json::Value::Null)
}

/// Write `module_specific.v` and drop the legacy `speaker_id`, preserving every
/// other key in the file. Best-effort: a read/write failure is ignored (the
/// in-memory `config.v` is still correct).
fn write_config(path: &Path, v: i32) {
    let Ok(data) = std::fs::read_to_string(path) else { return };
    let Ok(mut root) = serde_json::from_str::<serde_json::Value>(&data) else { return };
    let Some(obj) = root.as_object_mut() else { return };
    let ms = obj
        .entry("module_specific".to_string())
        .or_insert_with(|| serde_json::json!({}));
    let Some(ms) = ms.as_object_mut() else { return };
    ms.insert("v".to_string(), serde_json::json!(v));
    ms.remove("speaker_id");
    if let Ok(pretty) = serde_json::to_string_pretty(&root) {
        let _ = std::fs::write(path, pretty);
    }
}

/// Per-user TTS settings parsed from `UserData.user_config` (`tts` namespace,
/// falling back to the legacy `tts-rs` key).
#[derive(Debug, Clone, Default, PartialEq)]
struct UserTtsSettings {
    voice: Option<i32>,
    volume: Option<f32>,
    rate: Option<f32>,
    pitch: Option<f32>,
    prompt: Option<String>,
    extras: serde_json::Map<String, serde_json::Value>,
}

/// A voice id from user config: a non-negative JSON number or numeric string.
fn parse_user_voice(v: &serde_json::Value) -> Option<i32> {
    use serde_json::Value;
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                (i >= 0).then(|| i.min(i32::MAX as i64) as i32)
            } else {
                let f = n.as_f64()?;
                (f.is_finite() && f >= 0.0 && f.fract() == 0.0)
                    .then(|| f.min(i32::MAX as f64) as i32)
            }
        }
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .ok()
            .filter(|i| *i >= 0)
            .map(|i| i.min(i32::MAX as i64) as i32),
        _ => None,
    }
}

/// A volume from user config: a JSON number or numeric string in 0.0..=1.0.
fn parse_user_volume(v: &serde_json::Value) -> Option<f32> {
    use serde_json::Value;
    let f: f64 = match v {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    (f.is_finite() && (0.0..=1.0).contains(&f)).then_some(f as f32)
}

/// Clamp a rate/speed to the sensible 0.25..=4.0 range, ignoring non-positive
/// or non-finite values.
fn normalize_rate(r: f32) -> Option<f32> {
    (r.is_finite() && r > 0.0).then(|| r.clamp(0.25, 4.0))
}

/// Clamp a pitch to -24..=24, ignoring non-finite values.
fn normalize_pitch(p: f32) -> Option<f32> {
    p.is_finite().then(|| p.clamp(-24.0, 24.0))
}

/// A rate from user config: positive finite number or numeric string, clamped.
fn parse_user_rate(v: &serde_json::Value) -> Option<f32> {
    json_f32(v).and_then(normalize_rate)
}

/// A pitch from user config: finite number or numeric string, clamped.
fn parse_user_pitch(v: &serde_json::Value) -> Option<f32> {
    json_f32(v).and_then(normalize_pitch)
}

/// A prompt/instruction from user config: a non-empty string.
fn parse_user_prompt(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

const KNOWN_USER_TTS_KEYS: &[&str] = &[
    "voice",
    "v",
    "speaker_id",
    "volume",
    "rate",
    "speed",
    "pitch",
    "prompt",
    "instruction",
];

/// Parse user TTS settings from a user-config namespace map. Malformed JSON or
/// unusable fields are ignored (falling back to module config defaults).
fn parse_user_tts_settings(map: &HashMap<String, String>) -> UserTtsSettings {
    let Some(raw) = map
        .get("tts")
        .or_else(|| map.get("tts-rs"))
    else {
        return UserTtsSettings::default();
    };
    let Ok(serde_json::Value::Object(obj)) = serde_json::from_str::<serde_json::Value>(raw)
    else {
        return UserTtsSettings::default();
    };
    let voice = ["voice", "v", "speaker_id"]
        .iter()
        .find_map(|key| obj.get(*key).and_then(parse_user_voice));
    let volume = obj.get("volume").and_then(parse_user_volume);
    let rate = ["rate", "speed"]
        .iter()
        .find_map(|key| obj.get(*key).and_then(parse_user_rate));
    let pitch = obj.get("pitch").and_then(parse_user_pitch);
    let prompt = ["prompt", "instruction"]
        .iter()
        .find_map(|key| obj.get(*key).and_then(parse_user_prompt));
    let extras = obj
        .iter()
        .filter(|(k, _)| !KNOWN_USER_TTS_KEYS.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    UserTtsSettings {
        voice,
        volume,
        rate,
        pitch,
        prompt,
        extras,
    }
}

/// Resolved per-message render settings (precedence: message > user > module).
#[derive(Debug, Clone, PartialEq)]
struct RenderSettings {
    rate: f32,
    pitch: Option<f32>,
    prompt: Option<String>,
    extras: serde_json::Map<String, serde_json::Value>,
}

/// Merge message flags, per-user config and module defaults with precedence
/// message > user > module.
fn resolve_render_settings(
    args: &TtsArgs,
    user: &UserTtsSettings,
    config: &Config,
) -> RenderSettings {
    let rate = args
        .rate
        .or(user.rate)
        .or_else(|| normalize_rate(config.rate))
        .unwrap_or(1.0);
    let pitch = args
        .pitch
        .or(user.pitch)
        .or_else(|| config.pitch.and_then(normalize_pitch));
    let prompt = args
        .prompt
        .clone()
        .or_else(|| user.prompt.clone())
        .or_else(|| {
            (!config.prompt.trim().is_empty()).then(|| config.prompt.clone())
        });
    let mut extras = user.extras.clone();
    for (k, v) in &args.extras {
        extras.insert(k.clone(), v.clone());
    }
    RenderSettings {
        rate,
        pitch,
        prompt,
        extras,
    }
}

fn user_tts_config(ud: &UserData) -> UserTtsSettings {
    parse_user_tts_settings(&ud.user_config)
}

/// The speaker id to render with. A per-message `-v` wins, then the user's
/// saved config voice, then the CURRENT `v` read from `config.json` on disk (so
/// a saved config change is honoured on the next message with no restart),
/// falling back to the in-memory value then the module default (0). Clamped to
/// the flag's declared range.
fn resolve_voice(
    override_id: Option<i32>,
    user_id: Option<i32>,
    in_mem_v: Option<i32>,
    disk_v: Option<i32>,
) -> i32 {
    override_id
        .or(user_id)
        .or(disk_v)
        .or(in_mem_v)
        .unwrap_or(0)
        .clamp(0, 903)
}

/// Read `module_specific.v` from `config.json` on disk (best-effort), so a
/// config edit takes effect on the next message instead of requiring a restart.
/// Called only when a message supplies no `-v` override.
fn current_config_v() -> Option<i32> {
    let data = std::fs::read_to_string("config.json").ok()?;
    let root: serde_json::Value = serde_json::from_str(&data).ok()?;
    root.get("module_specific")
        .and_then(|ms| ms.get("v"))
        .and_then(json_i32)
}

// ── model / voice management ──────────────────────────────────────────────

const DEFAULT_MODEL_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models";

/// Where the model bundle is unpacked (module-local, never committed).
fn voices_dir() -> PathBuf {
    PathBuf::from("voices")
}

/// The bundle stem for a model string: `vits-piper-x` or a URL `.../x.tar.bz2`
/// both become `x`.
fn resolve_bundle(model: &str) -> String {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .trim_end_matches(".tar.bz2")
        .to_string()
}

/// Download + unpack the model bundle into `voices/`, if not already present.
/// Called ONCE at startup, BEFORE connecting, so a slow first fetch never
/// stalls a live chat message.
fn ensure_model(config: &Config) -> Result<PathBuf, String> {
    // A local, already-unpacked directory is used as-is.
    if Path::new(&config.model).is_dir() {
        return Ok(PathBuf::from(&config.model));
    }

    let stem = resolve_bundle(&config.model);
    let dir = voices_dir().join(&stem);
    // The bundle's .onnx is named after the VOICE (e.g. en_US-lessac-medium),
    // not the bundle dir, so scan for any .onnx rather than a fixed name.
    let has_onnx = std::fs::read_dir(&dir)
        .map(|entries| {
            entries.flatten().any(|e| {
                e.path()
                    .extension()
                    .map(|x| x == "onnx")
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    if has_onnx {
        info!("TTS model {stem} already present at {}", dir.display());
        return Ok(dir);
    }

    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;

    let url = if config.model.starts_with("http") {
        config.model.clone()
    } else {
        format!("{DEFAULT_MODEL_URL}/{}.tar.bz2", config.model)
    };
    let archive = dir.join(format!("{stem}.tar.bz2"));
    info!("fetching TTS model {stem} from {url}...");
    download_file(&url, &archive)?;
    unpack_bz2(&archive, &dir)?;
    std::fs::remove_file(&archive).ok();

    let has_onnx = std::fs::read_dir(&dir)
        .map(|entries| {
            entries.flatten().any(|e| {
                e.path()
                    .extension()
                    .map(|x| x == "onnx")
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);
    if !has_onnx {
        return Err(format!(
            "model bundle did not contain any .onnx (unexpected archive layout in {})",
            dir.display()
        ));
    }
    info!("TTS model {stem} ready at {}", dir.display());
    Ok(dir)
}

/// Minimal HTTPS GET to a file. Uses `ureq` (small, std-TLS) — no heavyweight
/// HTTP client, and it inherits the OS trust store so public model downloads
/// just work.
fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    let resp = ureq::get(url)
        .timeout(Duration::from_secs(600))
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?;
    let mut body = Vec::new();
    let mut reader = resp.into_reader();
    std::io::copy(&mut reader, &mut body).map_err(|e| format!("read {url}: {e}"))?;
    std::fs::write(dest, &body).map_err(|e| format!("write {}: {e}", dest.display()))?;
    Ok(())
}

fn unpack_bz2(archive: &Path, dest: &Path) -> Result<(), String> {
    let data = std::fs::read(archive).map_err(|e| format!("read {}: {e}", archive.display()))?;
    let mut decoder = bzip2::read::BzDecoder::new(data.as_slice());
    let mut decoded = Vec::new();
    std::io::copy(&mut decoder, &mut decoded).map_err(|e| format!("bzip2: {e}"))?;

    // The archives carry a top-level directory named after the bundle (e.g.
    // `vits-piper-en_US-lessac-medium/...`). We already created `dest` as that
    // same name, so strip the first path component to avoid `dest/dest/...`.
    let mut ar = tar::Archive::new(decoded.as_slice());
    let mut entries = ar
        .entries()
        .map_err(|e| format!("tar entries: {e}"))?;
    while let Some(Ok(mut entry)) = entries.next() {
        let path = entry
            .path()
            .map_err(|e| format!("tar path: {e}"))?
            .into_owned();
        // Drop the first component (the bundle dir name).
        let stripped: PathBuf = path.components().skip(1).collect();
        let out_path = dest.join(stripped);
        if entry.header().entry_type().is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| format!("mkdir: {e}"))?;
        } else if entry.header().entry_type().is_file() {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
            }
            entry
                .unpack(&out_path)
                .map_err(|e| format!("unpack {}: {e}", out_path.display()))?;
        }
    }
    Ok(())
}

// ── connection / message loop ─────────────────────────────────────────────

#[derive(Clone)]
struct Session {
    auth_token: String,
    module_name: String,
    instance_uuid7: String,
}

/// A tiny rolling "recently rendered" set so a re-delivered message is acked
/// from cache instead of re-rendered (the Python module does the same).
#[derive(Default)]
struct Dedup {
    recent: VecDeque<String>,
    cap: usize,
}

impl Dedup {
    fn new(cap: usize) -> Self {
        Self { recent: VecDeque::new(), cap: cap.max(1) }
    }
    fn contains(&self, id: &str) -> bool {
        self.recent.iter().any(|x| x == id)
    }
    fn insert(&mut self, id: String) {
        self.recent.push_back(id);
        while self.recent.len() > self.cap {
            self.recent.pop_front();
        }
    }
}

/// Build the reply container that acks an IN-PROCESS message (with audio if we
/// rendered some). The processed message is echoed UNCHANGED (this module only
/// adds audio); empty audio is still a valid ack — the stage completes.
/// The acting user's UUID7: `chat.user_data.uuid`, falling back to
/// `chat.user_uuid7`.
fn chat_actor_uuid7(chat: &ChatMessage) -> Option<String> {
    let from_data = chat
        .user_data
        .as_ref()
        .map(|u| u.uuid.trim())
        .filter(|u| !u.is_empty());
    if let Some(u) = from_data {
        return Some(u.to_string());
    }
    let fallback = chat.user_uuid7.trim();
    (!fallback.is_empty()).then(|| fallback.to_string())
}

fn reply_container(s: &Session, chat: &ChatMessage, msg: String) -> ContainerForEngine {
    let handle = chat
        .user_data
        .as_ref()
        .map(|u| u.username.clone())
        .unwrap_or_default();
    ContainerForEngine {
        version: 3,
        auth_token: s.auth_token.clone(),
        module_name: s.module_name.clone(),
        module_instance_uuid7: s.instance_uuid7.clone(),
        payload: Some(EnginePayload::SendToPlatforms(SendToPlatforms {
            msg,
            level: 0,
            module_uuid7: s.instance_uuid7.clone(),
            pid: String::new(),
            platform: chat.platform.clone(),
            actor_platform: chat.platform.clone(),
            actor_handle: handle,
            actor_uuid7: chat_actor_uuid7(chat).unwrap_or_default(),
            channel_id: chat.channel_id.clone(),
            ..Default::default()
        })),
    }
}

fn saved_tts_summary(chat: &ChatMessage) -> String {
    let raw = chat
        .user_data
        .as_ref()
        .and_then(|u| u.user_config.get("tts").or_else(|| u.user_config.get("tts-rs")));
    match raw.and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok()) {
        Some(v) if !v.is_null() => format!("Saved TTS settings: {v}"),
        _ => "No saved TTS settings.".to_string(),
    }
}

fn parse_update_result(res: &DatabaseQueryResult) -> Result<serde_json::Value, String> {
    if !res.success {
        return Err(if res.error.is_empty() {
            "request failed".to_string()
        } else {
            res.error.clone()
        });
    }
    let value: serde_json::Value = serde_json::from_slice(&res.result_blob)
        .map_err(|_| "could not read user config response".to_string())?;
    if value.get("success").and_then(|s| s.as_bool()) == Some(false) {
        return Err(value
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or("request failed")
            .to_string());
    }
    Ok(value)
}

fn format_update_success(
    value: &serde_json::Value,
    requested: &serde_json::Map<String, serde_json::Value>,
) -> String {
    let shown = value
        .get("config")
        .and_then(|c| c.get("tts"))
        .cloned()
        .filter(|v| !v.is_null())
        .unwrap_or_else(|| serde_json::Value::Object(requested.clone()));
    format!("Saved TTS settings: {shown}")
}

fn ack_in_process(
    s: &Session,
    process: MessageInProcess,
    audio: Vec<u8>,
    audio_type: String,
) -> ContainerForEngine {
    ContainerForEngine {
        version: 3,
        auth_token: s.auth_token.clone(),
        module_name: s.module_name.clone(),
        module_instance_uuid7: s.instance_uuid7.clone(),
        payload: Some(EnginePayload::MessageInProcess(MessageInProcess {
            message_uuid7: process.message_uuid7,
            raw_message: process.raw_message,
            processed_message: process.processed_message,
            abandon_message: false,
            audio,
            audio_type,
        })),
    }
}

async fn send_container(write: &Arc<AsyncMutex<WsWriteHalf>>, container: ContainerForEngine) {
    let mut buf = Vec::new();
    if container.encode(&mut buf).is_ok() {
        let mut w = write.lock().await;
        let _ = w.send(WsMessage::Binary(buf)).await;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let subscriber = FmtSubscriber::builder()
        .with_max_level(tracing::Level::INFO)
        .with_writer(std::io::stderr)
        .finish();
    tracing::subscriber::set_global_default(subscriber)
        .map_err(|e| format!("tracing init: {e}"))?;

    // Config first: the model is fetched BEFORE we connect, so the first
    // message is never the thing that triggers a slow download.
    let (config, _specific) = load_config(Path::new("config.json"));
    let model_dir = ensure_model(&config)?;

    // Spawn the session task: it connects, reads messages, and reconnects
    // with backoff when the socket drops. Main then just keeps the process
    // alive (same shape as every other Rust module).
    let cfg = config.clone();
    let dir = model_dir.clone();
    tokio::spawn(async move {
        session_loop(&cfg, &dir).await;
    });

    loop {
        tokio::time::sleep(Duration::from_secs(3600)).await;
    }
}

async fn session_loop(config: &Config, model_dir: &Path) {
    let mut backoff = config.reconnect_base_secs;
    loop {
        match run_session(config, model_dir).await {
            Ok(()) => {}
            Err(e) => error!("session error: {e}"),
        }
        warn!("engine disconnected — reconnecting in {backoff}s");
        tokio::time::sleep(Duration::from_secs(backoff as u64)).await;
        backoff = (backoff * 2).min(config.reconnect_max_secs.max(1));
    }
}

async fn run_session(
    config: &Config,
    model_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let client = CockatielClient::connect("config.json").await?;
    let (write, read) = client.stream.split();
    let write_shared: Arc<AsyncMutex<WsWriteHalf>> = Arc::new(AsyncMutex::new(write));
    let session = Session {
        auth_token: client.auth_token.clone(),
        module_name: client.config.module_name.clone(),
        instance_uuid7: client.instance_uuid7.clone(),
    };

    let _ = mpsc::unbounded_channel::<PromptResponse>();

    // Register the `!tts` command so the engine routes ONLY `!tts` messages to
    // this module (command scoping). The engine sends a module that registered
    // specific commands nothing else — so this module no longer receives (and
    // has to discard) every chat message.
    let commands = ContainerForEngine {
        version: 3,
        auth_token: session.auth_token.clone(),
        module_name: session.module_name.clone(),
        module_instance_uuid7: session.instance_uuid7.clone(),
        payload: Some(EnginePayload::Commands(Commands {
            commands: vec![Command {
                command_name: TTS_COMMAND.to_string(),
                command_flag: "!".to_string(),
                command_description: "read a message out loud via TTS".to_string(),
                command_flags: vec![
                    Flag {
                        flag_name: "v".to_string(),
                        flag_description: "voice/speaker id for the current model (overrides the config default)".to_string(),
                        limiting_type: 3, // FLAG_LIMIT_TYPE_RANGE
                        min_val: 0.0,
                        max_val: 903.0,
                        options: vec![],
                        value: String::new(),
                    },
                    Flag {
                        flag_name: "r".to_string(),
                        flag_description: "speaking rate/speed (0.25..=4.0, default 1.0)".to_string(),
                        limiting_type: 3, // FLAG_LIMIT_TYPE_RANGE
                        min_val: 0.25,
                        max_val: 4.0,
                        options: vec![],
                        value: String::new(),
                    },
                    Flag {
                        flag_name: "s".to_string(),
                        flag_description: "alias for -r: speaking rate/speed (0.25..=4.0, default 1.0)".to_string(),
                        limiting_type: 3, // FLAG_LIMIT_TYPE_RANGE
                        min_val: 0.25,
                        max_val: 4.0,
                        options: vec![],
                        value: String::new(),
                    },
                    Flag {
                        flag_name: "p".to_string(),
                        flag_description: "pitch (finite float, e.g. semitones; forwarded to capable models)".to_string(),
                        limiting_type: 3, // FLAG_LIMIT_TYPE_RANGE
                        min_val: -24.0,
                        max_val: 24.0,
                        options: vec![],
                        value: String::new(),
                    },
                    Flag {
                        flag_name: "prompt".to_string(),
                        flag_description: "prompt/instruction for LLM-capable TTS models (not spoken)".to_string(),
                        limiting_type: 1, // FLAG_LIMIT_TYPE_ANY
                        min_val: 0.0,
                        max_val: 0.0,
                        options: vec![],
                        value: String::new(),
                    },
                ],
                raw_args: String::new(),
            }],
            alert_on_unknown_command: false,
        })),
    };
    send_container(&write_shared, commands).await;

    let mut read = read;

    // Load the TTS engine once per session.
    let tts = build_tts(model_dir)?;

    let mut dedup = Dedup::new(1000);
    let max_chars = config.max_chars.max(1);
    let max_audio_bytes = config.max_audio_bytes;
    let pending_queries: Arc<AsyncMutex<HashMap<String, oneshot::Sender<DatabaseQueryResult>>>> =
        Arc::new(AsyncMutex::new(HashMap::new()));
    let mut query_seq: u64 = 0;

    // Run the read loop inline: it returns when the socket drops, so the
    // caller (session_loop) can reconnect with backoff.
    loop {
        let Some(msg) = read.next().await else { break };
            let data = match msg {
                Ok(WsMessage::Binary(d)) => d,
                Ok(WsMessage::Close(_)) => break,
                Ok(_) => continue,
                Err(e) => {
                    warn!("ws error: {e}");
                    break;
                }
            };
            let Ok(container) = ContainerForModule::decode(data.as_ref()) else {
                continue;
            };

            match container.payload {
                Some(ModulePayload::AuthVerify(_)) => {
                    let reply = ContainerForEngine {
                        version: 3,
                        auth_token: session.auth_token.clone(),
                        module_name: session.module_name.clone(),
                        module_instance_uuid7: session.instance_uuid7.clone(),
                        payload: Some(EnginePayload::AuthVerify(AuthVerify {
                            cur_auth: session.auth_token.clone(),
                        })),
                    };
                    send_container(&write_shared, reply).await;
                }
                Some(ModulePayload::MessagePreProcess(pre)) => {
                    if !pre.message_uuid7.is_empty() {
                        let receipt = ContainerForEngine {
                            version: 3,
                            auth_token: session.auth_token.clone(),
                            module_name: session.module_name.clone(),
                            module_instance_uuid7: session.instance_uuid7.clone(),
                            payload: Some(EnginePayload::MessageAck(MessageAck {
                                message_uuid7: pre.message_uuid7.clone(),
                            })),
                        };
                        send_container(&write_shared, receipt).await;
                    }
                    // Pass-through ack so a stray pre-process frame never
                    // stalls the chain (this module renders in-process).
                    let ack = ContainerForEngine {
                        version: 3,
                        auth_token: session.auth_token.clone(),
                        module_name: session.module_name.clone(),
                        module_instance_uuid7: session.instance_uuid7.clone(),
                        payload: Some(EnginePayload::MessagePreProcess(MessagePreProcess {
                            message_uuid7: pre.message_uuid7,
                            raw_message: pre.raw_message,
                            audio: pre.audio,
                            audio_type: pre.audio_type,
                        })),
                    };
                    send_container(&write_shared, ack).await;
                }
                Some(ModulePayload::MessageInProcess(process)) => {
                    if !process.message_uuid7.is_empty() {
                        let receipt = ContainerForEngine {
                            version: 3,
                            auth_token: session.auth_token.clone(),
                            module_name: session.module_name.clone(),
                            module_instance_uuid7: session.instance_uuid7.clone(),
                            payload: Some(EnginePayload::MessageAck(MessageAck {
                                message_uuid7: process.message_uuid7.clone(),
                            })),
                        };
                        send_container(&write_shared, receipt).await;
                    }
                    let uuid = process.message_uuid7.clone();
                    let engine_command = process
                        .raw_message
                        .as_ref()
                        .and_then(|cm| cm.command.as_ref())
                        .map(|c| {
                            (
                                c.command_flag.clone(),
                                c.command_name.clone(),
                                c.raw_args.clone(),
                            )
                        })
                        .filter(|(_, name, _)| name.eq_ignore_ascii_case(TTS_COMMAND));
                    // `tts set ...` saves the caller's user-config TTS
                    // defaults instead of speaking. Detect it BEFORE normal
                    // speech parsing. Always ack the message with empty audio
                    // first so the pipeline never stalls, then do the save in
                    // the background waiting on the query result.
                    let set_cmd = engine_command
                        .as_ref()
                        .and_then(|(_, _, raw_args)| parse_tts_set_command(raw_args));
                    if let Some(set_cmd) = set_cmd {
                        let chat = process.raw_message.clone();
                        send_container(
                            &write_shared,
                            ack_in_process(&session, process, Vec::new(), String::new()),
                        )
                        .await;
                        let Some(chat) = chat else {
                            warn!("tts set message has no raw chat metadata; ignoring");
                            continue;
                        };
                        let (flag, name, _) = engine_command.as_ref().unwrap();
                        let usage = tts_set_usage(flag, name);
                        match set_cmd {
                            Ok(TtsSetCommand::Help) => {
                                let msg = format!(
                                    "{usage}\n{}",
                                    saved_tts_summary(&chat)
                                );
                                send_container(
                                    &write_shared,
                                    reply_container(&session, &chat, msg),
                                )
                                .await;
                            }
                            Err(e) => {
                                let msg = format!(
                                    "Could not save TTS settings: {e}\n{usage}"
                                );
                                send_container(
                                    &write_shared,
                                    reply_container(&session, &chat, msg),
                                )
                                .await;
                            }
                            Ok(TtsSetCommand::Set(patch)) => {
                                let Some(uuid7) = chat_actor_uuid7(&chat) else {
                                    send_container(
                                        &write_shared,
                                        reply_container(
                                            &session,
                                            &chat,
                                            "Could not identify your user account (missing user UUID)."
                                                .to_string(),
                                        ),
                                    )
                                    .await;
                                    continue;
                                };
                                let payload = build_tts_update_payload(&uuid7, &patch);
                                query_seq += 1;
                                let query_id = format!(
                                    "{QUERY_UPDATE_USER_CONFIG}:{}-{}",
                                    session.instance_uuid7, query_seq
                                );
                                let (tx, rx) = oneshot::channel();
                                pending_queries
                                    .lock()
                                    .await
                                    .insert(query_id.clone(), tx);
                                let query = ContainerForEngine {
                                    version: 3,
                                    auth_token: session.auth_token.clone(),
                                    module_name: session.module_name.clone(),
                                    module_instance_uuid7: session.instance_uuid7.clone(),
                                    payload: Some(EnginePayload::DatabaseQuery(DatabaseQuery {
                                        query_id: query_id.clone(),
                                        sql: payload.to_string(),
                                        params: vec![],
                                    })),
                                };
                                send_container(&write_shared, query).await;
                                let write_task = Arc::clone(&write_shared);
                                let pending_task = Arc::clone(&pending_queries);
                                let session_task = session.clone();
                                tokio::spawn(async move {
                                    let outcome = match tokio::time::timeout(
                                        Duration::from_secs(10),
                                        rx,
                                    )
                                    .await
                                    {
                                        Ok(Ok(res)) => parse_update_result(&res)
                                            .map(|v| format_update_success(&v, &patch)),
                                        Ok(Err(_)) => {
                                            Err("request was cancelled".to_string())
                                        }
                                        Err(_) => {
                                            pending_task
                                                .lock()
                                                .await
                                                .remove(&query_id);
                                            Err("request timed out".to_string())
                                        }
                                    };
                                    let msg = match outcome {
                                        Ok(m) => m,
                                        Err(e) => {
                                            format!("Could not save TTS settings: {e}")
                                        }
                                    };
                                    send_container(
                                        &write_task,
                                        reply_container(&session_task, &chat, msg),
                                    )
                                    .await;
                                });
                            }
                        }
                        continue;
                    }
                    // COMMAND-SCOPED: this module only renders `tts ...`
                    // messages. Anything else is acknowledged empty (the stage
                    // completes with no audio) so the module never speaks chat
                    // the user didn't ask for.
                    let args = engine_command
                        .as_ref()
                        .map(|(_, _, raw_args)| parse_tts_command(raw_args));
                    let Some(args) = args else {
                        send_container(
                            &write_shared,
                            ack_in_process(&session, process, Vec::new(), String::new()),
                        )
                        .await;
                        continue;
                    };
                    let mut text = args.text.clone();
                    if text.trim().is_empty() {
                        // A bare `!tts` with nothing to say still acks.
                        send_container(
                            &write_shared,
                            ack_in_process(&session, process, Vec::new(), String::new()),
                        )
                        .await;
                        continue;
                    }
                    if text.chars().count() > max_chars {
                        text = text.chars().take(max_chars).collect();
                    }

                    // `-v <id>` overrides for this message only; otherwise the
                    // user's saved config voice wins, then the module config
                    // read FRESH from disk so a saved change applies without a
                    // restart.
                    let user_settings = process
                        .raw_message
                        .as_ref()
                        .and_then(|cm| cm.user_data.as_ref())
                        .map(user_tts_config)
                        .unwrap_or_default();
                    let sid = resolve_voice(
                        args.voice,
                        user_settings.voice,
                        config.v,
                        current_config_v(),
                    );
                    let volume = user_settings.volume.unwrap_or(config.volume);
                    let settings = resolve_render_settings(&args, &user_settings, config);

                    let safe = get_safe_filename(&text, 50);
                    let cached = PathBuf::from("clips")
                        .join(format!("{safe}_{}.wav", &uuid[..uuid.len().min(8)]));

                    if dedup.contains(&uuid) {
                        info!("re-delivered message {uuid}; re-sending cached clip");
                        let audio = std::fs::read(&cached).unwrap_or_default();
                        send_container(
                            &write_shared,
                            ack_in_process(&session, process, audio, "audio/wav".into()),
                        )
                        .await;
                        continue;
                    }

                    info!("rendering speech for {uuid}: {text:?} (voice {sid})");
                    let rendered = render(&tts, &text, &cached, sid, volume, &settings);
                    let (audio, audio_type) = match rendered {
                        Ok(bytes) => {
                            if bytes.len() > max_audio_bytes {
                                warn!(
                                    "clip for {uuid} is {} bytes — over {max_audio_bytes} cap; dropping audio",
                                    bytes.len()
                                );
                                (Vec::new(), String::new())
                            } else {
                                (bytes, "audio/wav".to_string())
                            }
                        }
                        Err(e) => {
                            error!("render failed for {uuid}: {e}");
                            (Vec::new(), String::new())
                        }
                    };
                    dedup.insert(uuid.clone());
                    send_container(
                        &write_shared,
                        ack_in_process(&session, process, audio, audio_type),
                    )
                    .await;
                }
                Some(ModulePayload::MessagePostProcess(post)) => {
                    // This module renders in-process now, so it is not normally
                    // sent post-process frames. Pass-through ack (echoing every
                    // incoming field) so a stray frame can never stall the
                    // chain — mirroring the pre-process arm.
                    if !post.message_uuid7.is_empty() {
                        let receipt = ContainerForEngine {
                            version: 3,
                            auth_token: session.auth_token.clone(),
                            module_name: session.module_name.clone(),
                            module_instance_uuid7: session.instance_uuid7.clone(),
                            payload: Some(EnginePayload::MessageAck(MessageAck {
                                message_uuid7: post.message_uuid7.clone(),
                            })),
                        };
                        send_container(&write_shared, receipt).await;
                    }
                    let ack = ContainerForEngine {
                        version: 3,
                        auth_token: session.auth_token.clone(),
                        module_name: session.module_name.clone(),
                        module_instance_uuid7: session.instance_uuid7.clone(),
                        payload: Some(EnginePayload::MessagePostProcess(MessagePostProcess {
                            message_uuid7: post.message_uuid7,
                            raw_message: post.raw_message,
                            processed_message: post.processed_message,
                            audio: post.audio,
                            audio_type: post.audio_type,
                        })),
                    };
                    send_container(&write_shared, ack).await;
                }
                Some(ModulePayload::DatabaseQueryResult(res)) => {
                    let tx = pending_queries.lock().await.remove(&res.query_id);
                    if let Some(tx) = tx {
                        let _ = tx.send(res);
                    } else {
                        warn!("unmatched database query result: {}", res.query_id);
                    }
                }
                Some(ModulePayload::Shutdown(_)) => {
                    info!("Engine requested shutdown — exiting");
                    std::process::exit(0);
                }
                _ => {}
        }
    }

    Ok(())
}

/// Build the sherpa-onnx TTS engine from an unpacked model directory.
fn build_tts(model_dir: &Path) -> Result<OfflineTts, String> {
    let onnx = std::fs::read_dir(model_dir)
        .map_err(|e| format!("list {}: {e}", model_dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().map(|x| x == "onnx").unwrap_or(false))
        .ok_or_else(|| format!("no .onnx found in {}", model_dir.display()))?;

    let tokens = model_dir.join("tokens.txt");
    if !tokens.exists() {
        return Err(format!("no tokens.txt in {}", model_dir.display()));
    }
    let data_dir = model_dir.join("espeak-ng-data");
    let data_dir = if data_dir.is_dir() {
        data_dir
    } else {
        model_dir.to_path_buf()
    };

    let config = OfflineTtsConfig {
        model: sherpa_onnx::OfflineTtsModelConfig {
            vits: OfflineTtsVitsModelConfig {
                model: Some(onnx.to_string_lossy().into_owned()),
                tokens: Some(tokens.to_string_lossy().into_owned()),
                noise_scale: 0.667,
                noise_scale_w: 0.8,
                length_scale: 1.0,
                data_dir: Some(data_dir.to_string_lossy().into_owned()),
                ..Default::default()
            },
            num_threads: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    OfflineTts::create(&config).ok_or_else(|| "sherpa-onnx OfflineTts::create failed".to_string())
}

/// Scale normalized PCM samples by `volume`, clamping the gain to 0.0..=1.0 and
/// each sample to -1.0..=1.0 so a boosted sample never wraps.
fn apply_gain(samples: &[f32], volume: f32) -> Vec<f32> {
    let gain = volume.clamp(0.0, 1.0);
    samples
        .iter()
        .map(|s| (s * gain).clamp(-1.0, 1.0))
        .collect()
}

/// Build the sherpa-onnx generation config from resolved settings: `rate`
/// becomes `speed`, while pitch/prompt/extras are forwarded via the model
/// extra map (capable models read them; VITS may ignore pitch/prompt).
fn build_generation_config(sid: i32, settings: &RenderSettings) -> GenerationConfig {
    let mut extra: HashMap<String, serde_json::Value> = HashMap::new();
    for (k, v) in &settings.extras {
        extra.insert(k.clone(), v.clone());
    }
    if let Some(pitch) = settings.pitch {
        extra.insert("pitch".to_string(), serde_json::json!(pitch));
    }
    if let Some(prompt) = &settings.prompt {
        if !prompt.trim().is_empty() {
            extra.insert("prompt".to_string(), serde_json::json!(prompt));
        }
    }
    GenerationConfig {
        sid,
        speed: normalize_rate(settings.rate).unwrap_or(1.0),
        extra: (!extra.is_empty()).then_some(extra),
        ..Default::default()
    }
}

fn render(
    tts: &OfflineTts,
    text: &str,
    out: &Path,
    sid: i32,
    volume: f32,
    settings: &RenderSettings,
) -> Result<Vec<u8>, String> {
    let gen = build_generation_config(sid, settings);
    let audio = tts
        .generate_with_config(text, &gen, None::<fn(&[f32], f32) -> bool>)
        .ok_or_else(|| "synthesis returned no audio".to_string())?;
    std::fs::create_dir_all(out.parent().unwrap_or(Path::new(".")))
        .map_err(|e| format!("mkdir: {e}"))?;
    let volume = volume.clamp(0.0, 1.0);
    let wrote = if volume < 1.0 {
        let scaled = apply_gain(audio.samples(), volume);
        sherpa_onnx::write(out.to_string_lossy().as_ref(), &scaled, audio.sample_rate())
    } else {
        audio.save(out.to_string_lossy().as_ref())
    };
    if !wrote {
        return Err(format!("could not write {}", out.display()));
    }
    std::fs::read(out).map_err(|e| format!("read {}: {e}", out.display()))
}

fn get_safe_filename(text: &str, max: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_underscore = false;
    for c in text.chars() {
        if c.is_alphanumeric() || c == '-' {
            out.push(c);
            prev_underscore = false;
        } else if !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = out.trim_matches('_');
    trimmed.chars().take(max).collect()
}

/// A parsed `!tts [flags] <prompt>` invocation.
struct TtsArgs {
    /// The `-v <id>` voice/speaker override, when the caller supplied one.
    voice: Option<i32>,
    /// The `-r`/`-s` rate/speed override.
    rate: Option<f32>,
    /// The `-p` pitch override.
    pitch: Option<f32>,
    /// The `-prompt`/`-i`/`-instruction` prompt/instruction (not spoken).
    prompt: Option<String>,
    /// Unknown flags with their JSON-parsed (or string) values.
    extras: serde_json::Map<String, serde_json::Value>,
    /// The text to speak (the message with the command token and flags removed).
    text: String,
}

/// Tokenize the argument portion of a command, honouring double-quoted spans
/// (quotes are stripped; quoted spans stay part of their token).
fn tokenize_args(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    for c in input.chars() {
        match c {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    tokens.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            c => {
                current.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        tokens.push(current);
    }
    tokens
}

/// Tokenize `!tts set` arguments. Like `tokenize_args`, but a token that starts
/// with `{` or `[` is kept intact as JSON (including inner quotes and spaces)
/// so object/array extras can be saved. Quoted scalar values still have their
/// wrapping quotes stripped (`-prompt "warm narrator"`).
fn tokenize_set_args(input: &str) -> Vec<String> {
    let chars: Vec<char> = input.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let mut current = String::new();
        if chars[i] == '{' || chars[i] == '[' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escaped = false;
            while i < chars.len() {
                let c = chars[i];
                current.push(c);
                if in_str {
                    if escaped {
                        escaped = false;
                    } else if c == '\\' {
                        escaped = true;
                    } else if c == '"' {
                        in_str = false;
                    }
                } else if c == '"' {
                    in_str = true;
                } else if c == '{' || c == '[' {
                    depth += 1;
                } else if c == '}' || c == ']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            tokens.push(current);
            continue;
        }
        let mut in_quotes = false;
        let mut has_token = false;
        while i < chars.len() {
            let c = chars[i];
            if c == '"' {
                in_quotes = !in_quotes;
                has_token = true;
                i += 1;
                continue;
            }
            if c.is_whitespace() && !in_quotes {
                break;
            }
            current.push(c);
            has_token = true;
            i += 1;
        }
        if has_token {
            tokens.push(current);
        }
    }
    tokens
}

fn parse_rate_value(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().and_then(normalize_rate)
}

fn parse_pitch_value(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().and_then(normalize_pitch)
}

fn parse_extra_value(s: &str) -> serde_json::Value {
    serde_json::from_str::<serde_json::Value>(s.trim())
        .unwrap_or_else(|_| serde_json::Value::String(s.to_string()))
}

/// Strip an engine-provided `<flag><command>` prefix and return its trailing args.
/// Parse the engine-provided arguments for a `tts` command (`raw_args`).
///
/// Flag syntax mirrors the engine's parser: `-v 250`, `-v:250`, or a bare `-v`
/// (value "true"). Values may be quoted (`-prompt "warm narrator"`). Known
/// flags are `v`, `r`/`s`, `p`, and `prompt`/`i`/`instruction`; any other flag
/// with a value is captured into `extras` so it isn't spoken.
fn parse_tts_command(raw_args: &str) -> TtsArgs {
    let tokens = tokenize_args(raw_args);
    let mut voice: Option<i32> = None;
    let mut rate: Option<f32> = None;
    let mut pitch: Option<f32> = None;
    let mut prompt: Option<String> = None;
    let mut extras = serde_json::Map::new();
    let mut words: Vec<String> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.starts_with('-') && tok.len() > 1 && !is_negative_number(tok) {
            let body = &tok[1..];
            let (name, inline) = match body.split_once(':') {
                Some((n, v)) => (n, Some(v)),
                None => (body, None),
            };
            let value = if let Some(v) = inline {
                v.to_string()
            } else if i + 1 < tokens.len()
                && (!tokens[i + 1].starts_with('-') || is_negative_number(&tokens[i + 1]))
            {
                i += 1;
                tokens[i].clone()
            } else {
                "true".to_string()
            };
            if name.eq_ignore_ascii_case("v") {
                voice = value.trim().parse::<i32>().ok().filter(|n| *n >= 0);
            } else if name.eq_ignore_ascii_case("r") || name.eq_ignore_ascii_case("s") {
                rate = parse_rate_value(&value);
            } else if name.eq_ignore_ascii_case("p") {
                pitch = parse_pitch_value(&value);
            } else if name.eq_ignore_ascii_case("prompt")
                || name.eq_ignore_ascii_case("i")
                || name.eq_ignore_ascii_case("instruction")
            {
                prompt = (!value.trim().is_empty()).then_some(value);
            } else {
                extras.insert(name.to_string(), parse_extra_value(&value));
            }
        } else {
            words.push(tok.clone());
        }
        i += 1;
    }
    TtsArgs {
        voice,
        rate,
        pitch,
        prompt,
        extras,
        text: words.join(" "),
    }
}

/// Whether a token is a negative number (so it can be a flag value like `-p -3`
/// rather than a new flag).
fn is_negative_number(tok: &str) -> bool {
    tok.starts_with('-')
        && tok.len() > 1
        && tok[1..].parse::<f32>().map(|f| f.is_finite()).unwrap_or(false)
}

// ── per-user TTS default saving (`!tts set ...`) ───────────────────────────

const QUERY_UPDATE_USER_CONFIG: &str = "userdb_update_user_config";
const TTS_COMMAND: &str = "tts";

fn tts_set_usage(flag: &str, name: &str) -> String {
    format!(
        "Usage: {flag}{name} set [-v|voice <id>] [-r|-s|rate|speed <speed>] [-p|pitch <n>] [-prompt|-i|-instruction|prompt <text>] [-volume <0..1>] [--<extra> <value>] · use reset/none/unset/null to clear a key"
    )
}

/// Parsed `!tts set ...` action.
#[derive(Debug, Clone, PartialEq)]
enum TtsSetCommand {
    /// Bare `!tts set` (no arguments): show usage and the saved settings.
    Help,
    /// A validated patch of canonical/setting keys to save under `tts`.
    Set(serde_json::Map<String, serde_json::Value>),
}

/// Parse the engine-provided arguments for a `tts` command as a `set` action.
/// Returns `None` when the arguments are not a set command (so normal speech
/// parsing handles them).
fn parse_tts_set_command(raw_args: &str) -> Option<Result<TtsSetCommand, String>> {
    let tokens = tokenize_set_args(raw_args);
    let first = tokens.first()?;
    if !first.eq_ignore_ascii_case("set") {
        return None;
    }
    let args = &tokens[1..];
    if args.is_empty() {
        return Some(Ok(TtsSetCommand::Help));
    }
    Some(parse_set_pairs(args).map(TtsSetCommand::Set))
}

fn canonical_setting_key(key: &str) -> String {
    match key.to_ascii_lowercase().as_str() {
        "v" | "voice" => "voice",
        "r" | "s" | "rate" | "speed" => "rate",
        "p" | "pitch" => "pitch",
        "prompt" | "i" | "instruction" => "prompt",
        "volume" => "volume",
        _ => key,
    }
    .to_string()
}

/// Parse a setting value as JSON when possible, otherwise as a plain string.
fn parse_set_value(raw: &str) -> serde_json::Value {
    match serde_json::from_str::<serde_json::Value>(raw.trim()) {
        Ok(v) => v,
        Err(_) => serde_json::Value::String(raw.to_string()),
    }
}

fn validate_set_setting(
    key: &str,
    raw: &str,
) -> Result<(String, serde_json::Value), String> {
    let raw_trim = raw.trim();
    if matches!(
        raw_trim.to_ascii_lowercase().as_str(),
        "reset" | "none" | "unset"
    ) {
        return Ok((canonical_setting_key(key), serde_json::Value::Null));
    }
    let parsed = parse_set_value(raw_trim);
    if parsed.is_null() {
        return Ok((canonical_setting_key(key), serde_json::Value::Null));
    }
    match key.to_ascii_lowercase().as_str() {
        "v" | "voice" => {
            let n = parse_user_voice(&parsed).ok_or_else(|| {
                format!("invalid voice `{raw_trim}`: must be a non-negative integer")
            })?;
            Ok(("voice".to_string(), serde_json::json!(n)))
        }
        "r" | "s" | "rate" | "speed" => {
            let n = parse_user_rate(&parsed).ok_or_else(|| {
                format!("invalid rate `{raw_trim}`: must be a positive number (0.25..4.0)")
            })?;
            Ok(("rate".to_string(), serde_json::json!(n)))
        }
        "p" | "pitch" => {
            let n = parse_user_pitch(&parsed).ok_or_else(|| {
                format!("invalid pitch `{raw_trim}`: must be a finite number (-24..24)")
            })?;
            Ok(("pitch".to_string(), serde_json::json!(n)))
        }
        "prompt" | "i" | "instruction" => match parsed {
            serde_json::Value::String(s) => {
                Ok(("prompt".to_string(), serde_json::Value::String(s)))
            }
            _ => Err(format!(
                "invalid prompt `{raw_trim}`: must be a string"
            )),
        },
        "volume" => {
            let n = parse_user_volume(&parsed).ok_or_else(|| {
                format!("invalid volume `{raw_trim}`: must be a number in 0.0..=1.0")
            })?;
            Ok(("volume".to_string(), serde_json::json!(n)))
        }
        _ => Ok((key.to_string(), parsed)),
    }
}

fn parse_set_pairs(
    tokens: &[String],
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let mut patch = serde_json::Map::new();
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].trim();
        if tok.is_empty() {
            return Err("missing setting name".to_string());
        }
        let body = tok.trim_start_matches('-');
        let (key, inline_value) = match body.split_once(':') {
            Some((k, v)) => (k, Some(v)),
            None => (body, None),
        };
        if key.is_empty() {
            return Err(format!("missing setting name in `{tok}`"));
        }
        let raw_value = if let Some(v) = inline_value {
            v.to_string()
        } else {
            let Some(next) = tokens.get(i + 1) else {
                return Err(format!("missing value for `{key}`"));
            };
            if next.starts_with('-') && !is_negative_number(next) {
                return Err(format!("missing value for `{key}`"));
            }
            i += 1;
            next.clone()
        };
        let (canonical, value) = validate_set_setting(key, &raw_value)?;
        patch.insert(canonical, value);
        i += 1;
    }
    Ok(patch)
}

/// Build the engine's `userdb_update_user_config` payload for a TTS patch.
fn build_tts_update_payload(
    uuid7: &str,
    patch: &serde_json::Map<String, serde_json::Value>,
) -> serde_json::Value {
    serde_json::json!({
        "uuid7": uuid7,
        "patch": { "tts": serde_json::Value::Object(patch.clone()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_tts(raw_args: &str) -> TtsArgs {
        parse_tts_command(raw_args)
    }

    fn parse_tts_set(raw_args: &str) -> Option<Result<TtsSetCommand, String>> {
        parse_tts_set_command(raw_args)
    }

    #[test]
    fn parse_tts_accepts_raw_args() {
        assert_eq!(parse_tts_command("hello").text, "hello");
        assert_eq!(
            parse_tts_set_command("set -v 7"),
            parse_tts_set("set -v 7")
        );
        assert!(parse_tts_set_command("hello").is_none());
    }

    #[test]
    fn apply_gain_scales_and_clamps() {
        let samples = [0.5f32, -0.5, 1.0, -1.0];
        assert_eq!(
            apply_gain(&samples, 1.0),
            samples.to_vec(),
            "unity is a no-op"
        );
        assert_eq!(apply_gain(&samples, 0.5), vec![0.25, -0.25, 0.5, -0.5]);
        assert_eq!(apply_gain(&samples, 0.0), vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            apply_gain(&samples, 2.0),
            samples.to_vec(),
            "gain clamps to 1.0, samples stay within -1..=1"
        );
        assert_eq!(
            apply_gain(&samples, -1.0),
            vec![0.0, 0.0, 0.0, 0.0],
            "negative gain clamps to 0.0"
        );
    }

    #[test]
    fn dedup_evicts_oldest() {
        let mut d = Dedup::new(3);
        d.insert("a".into());
        d.insert("b".into());
        d.insert("c".into());
        assert!(d.contains("a"));
        d.insert("d".into());
        assert!(!d.contains("a"), "oldest evicted");
        assert!(d.contains("d"));
    }

    #[test]
    fn safe_filename_sanitizes() {
        assert_eq!(get_safe_filename("Hello, world! #1", 50), "Hello_world_1");
        assert_eq!(get_safe_filename("short", 5), "short");
    }

    #[test]
    fn resolve_bundle_stems_urls_and_names() {
        assert_eq!(resolve_bundle("vits-piper-en_US-lessac-medium"), "vits-piper-en_US-lessac-medium");
        assert_eq!(resolve_bundle("https://host/x/vits-piper-foo.tar.bz2"), "vits-piper-foo");
    }

    fn sample_process(processed: &str) -> MessageInProcess {
        MessageInProcess {
            message_uuid7: "msg-1".into(),
            raw_message: None,
            processed_message: processed.into(),
            abandon_message: false,
            audio: Vec::new(),
            audio_type: String::new(),
        }
    }

    #[test]
    fn ack_in_process_carries_audio_and_acks_the_stage() {
        let s = Session {
            auth_token: "tok".into(),
            module_name: "tts-rs".into(),
            instance_uuid7: "uuid-1".into(),
        };
        let c = ack_in_process(
            &s,
            sample_process("hello"),
            vec![1, 2, 3],
            "audio/wav".into(),
        );
        assert_eq!(c.module_name, "tts-rs");
        assert_eq!(c.auth_token, "tok");
        let ip = match c.payload {
            Some(EnginePayload::MessageInProcess(p)) => p,
            _ => panic!("expected MessageInProcess"),
        };
        assert_eq!(ip.message_uuid7, "msg-1");
        assert_eq!(ip.processed_message, "hello", "processed message echoed unchanged");
        assert!(!ip.abandon_message);
        assert_eq!(ip.audio, vec![1, 2, 3]);
        assert_eq!(ip.audio_type, "audio/wav");
    }

    #[test]
    fn empty_audio_is_a_valid_ack() {
        let s = Session {
            auth_token: "t".into(),
            module_name: "tts-rs".into(),
            instance_uuid7: "u".into(),
        };
        let c = ack_in_process(&s, sample_process(""), Vec::new(), String::new());
        let ip = match c.payload {
            Some(EnginePayload::MessageInProcess(p)) => p,
            _ => panic!("expected MessageInProcess"),
        };
        assert!(ip.audio.is_empty());
        assert_eq!(ip.audio_type, "");
    }

    #[test]
    fn non_tts_in_process_acks_empty_audio() {
        let s = Session {
            auth_token: "t".into(),
            module_name: "tts-rs".into(),
            instance_uuid7: "u".into(),
        };
        let process = sample_process("just chatting");
        let c = ack_in_process(&s, process, Vec::new(), String::new());
        let ip = match c.payload {
            Some(EnginePayload::MessageInProcess(p)) => p,
            _ => panic!("expected MessageInProcess"),
        };
        assert!(ip.audio.is_empty(), "non-!tts message acks with no audio");
        assert_eq!(ip.audio_type, "");
        assert_eq!(ip.processed_message, "just chatting");
    }

    #[test]
    fn parse_tts_parses_raw_args() {
        assert_eq!(parse_tts("hello world").text, "hello world");
        assert_eq!(parse_tts("  hello  ").text, "hello");
        assert_eq!(parse_tts("").text, "");
        assert_eq!(parse_tts("hello").text, "hello");
        assert_eq!(parse_tts("HELLO").text, "HELLO");
    }

    #[test]
    fn parse_tts_reads_the_voice_flag_and_strips_it_from_the_prompt() {
        // `-v <id>` (space form) is read and removed from the spoken prompt.
        let a = parse_tts("-v 250 hello chat");
        assert_eq!(a.voice, Some(250));
        assert_eq!(a.text, "hello chat");
        // `-v:<id>` (inline form).
        let b = parse_tts("-v:12 hi");
        assert_eq!(b.voice, Some(12));
        assert_eq!(b.text, "hi");
        // No flag -> no override (the config default is used).
        assert_eq!(parse_tts("hi there").voice, None);
        // Non-numeric value -> ignored.
        assert_eq!(parse_tts("-v loud hi").voice, None);
        // Unknown flags are consumed; the spoken text is what remains.
        let c = parse_tts("-r 1.5 -v 7 hello");
        assert_eq!(c.voice, Some(7));
        assert_eq!(c.rate, Some(1.5));
        assert_eq!(c.text, "hello");
        assert!(c.extras.is_empty());
    }

    #[test]
    fn parse_tts_parses_rate_aliases_and_clamps() {
        let r = parse_tts("-r 1.5 hi");
        assert_eq!(r.rate, Some(1.5));
        let s = parse_tts("-s:2.0 hi");
        assert_eq!(s.rate, Some(2.0));
        assert_eq!(parse_tts("-r 0.1 hi").rate, Some(0.25));
        assert_eq!(parse_tts("-r 9 hi").rate, Some(4.0));
        assert_eq!(parse_tts("-r -1 hi").rate, None);
        assert_eq!(parse_tts("-r nope hi").rate, None);
        assert_eq!(parse_tts("-r NaN hi").rate, None);
    }

    #[test]
    fn parse_tts_parses_pitch() {
        let p = parse_tts("-p 3 hi");
        assert_eq!(p.pitch, Some(3.0));
        assert_eq!(p.text, "hi");
        assert_eq!(parse_tts("-p -2.5 hi").pitch, Some(-2.5));
        assert_eq!(parse_tts("-p 100 hi").pitch, Some(24.0));
        assert_eq!(parse_tts("-p inf hi").pitch, None);
        assert_eq!(parse_tts("-p:1.5 hi").pitch, Some(1.5));
    }

    #[test]
    fn parse_tts_parses_quoted_prompt_and_aliases() {
        let a = parse_tts(r#"-prompt "warm narrator" hello"#);
        assert_eq!(a.prompt.as_deref(), Some("warm narrator"));
        assert_eq!(a.text, "hello");
        let b = parse_tts("-prompt:calm hello");
        assert_eq!(b.prompt.as_deref(), Some("calm"));
        let c = parse_tts("-i bright hello");
        assert_eq!(c.prompt.as_deref(), Some("bright"));
        let d = parse_tts(r#"-instruction "speak slowly" hello"#);
        assert_eq!(d.prompt.as_deref(), Some("speak slowly"));
        assert_eq!(d.text, "hello");
        let e = parse_tts(r#""quoted text" hello"#);
        assert_eq!(e.text, "quoted text hello");
    }

    #[test]
    fn parse_tts_captures_unknown_flags_as_extras() {
        let a = parse_tts("-temperature 0.7 -top_p 0.9 -language en -speaker 4 hello");
        assert_eq!(a.text, "hello");
        assert_eq!(a.extras.get("temperature"), Some(&serde_json::json!(0.7)));
        assert_eq!(a.extras.get("top_p"), Some(&serde_json::json!(0.9)));
        assert_eq!(a.extras.get("language"), Some(&serde_json::json!("en")));
        assert_eq!(a.extras.get("speaker"), Some(&serde_json::json!(4)));
        let b = parse_tts("-verbose -v 1 hello");
        assert_eq!(b.text, "hello");
        assert_eq!(b.extras.get("verbose"), Some(&serde_json::json!(true)));
        let c = parse_tts("-language:fr hello");
        assert_eq!(c.extras.get("language"), Some(&serde_json::json!("fr")));
    }

    fn set_patch(msg: &str) -> serde_json::Map<String, serde_json::Value> {
        match parse_tts_set(msg) {
            Some(Ok(TtsSetCommand::Set(p))) => p,
            other => panic!("expected set patch for {msg:?}, got {other:?}"),
        }
    }

    fn assert_float(value: &serde_json::Value, expected: f64) {
        let got = value.as_f64().expect("numeric value");
        assert!((got - expected).abs() < 1e-5, "got {got}, expected {expected}");
    }

    #[test]
    fn parse_tts_set_single_and_multiple_flags() {
        let a = set_patch("set -v 128");
        assert_eq!(a.get("voice"), Some(&serde_json::json!(128)));
        assert_eq!(a.len(), 1);

        let b = set_patch(
            r#"set -v 128 -r 1.2 -p -2 -prompt "warm narrator" -temperature 0.7"#,
        );
        assert_eq!(b.get("voice"), Some(&serde_json::json!(128)));
        assert_float(b.get("rate").unwrap(), 1.2);
        assert_float(b.get("pitch").unwrap(), -2.0);
        assert_eq!(
            b.get("prompt"),
            Some(&serde_json::json!("warm narrator"))
        );
        assert_eq!(b.get("temperature"), Some(&serde_json::json!(0.7)));
        assert_eq!(b.get("v"), None, "aliases canonicalize to voice");
        assert_eq!(b.get("r"), None, "aliases canonicalize to rate");
        assert_eq!(b.get("p"), None, "aliases canonicalize to pitch");

        let inline = set_patch("set -v:128 -r:1.5 -p:-3 -volume:0.5");
        assert_eq!(inline.get("voice"), Some(&serde_json::json!(128)));
        assert_float(inline.get("rate").unwrap(), 1.5);
        assert_float(inline.get("pitch").unwrap(), -3.0);
        assert_float(inline.get("volume").unwrap(), 0.5);

        assert_eq!(
            parse_tts_set("SET -V 7"),
            Some(Ok(TtsSetCommand::Set(
                [("voice".to_string(), serde_json::json!(7))]
                    .into_iter()
                    .collect()
            ))),
            "command, set token, and keys are case-insensitive"
        );
    }

    #[test]
    fn parse_tts_set_bare_keys_aliases_and_quoted_prompt() {
        let bare = set_patch(r#"set voice 128 rate 1.2 pitch -2 prompt "warm narrator""#);
        assert_eq!(bare.get("voice"), Some(&serde_json::json!(128)));
        assert_float(bare.get("rate").unwrap(), 1.2);
        assert_float(bare.get("pitch").unwrap(), -2.0);
        assert_eq!(bare.get("prompt"), Some(&serde_json::json!("warm narrator")));

        for (msg, key, expected) in [
            ("set -s 1.3", "rate", 1.3),
            ("set speed 1.3", "rate", 1.3),
            ("set rate 1.3", "rate", 1.3),
            ("set -r 1.3", "rate", 1.3),
            ("set -p 4", "pitch", 4.0),
            ("set pitch 4", "pitch", 4.0),
        ] {
            let p = set_patch(msg);
            assert_float(p.get(key).unwrap(), expected);
        }
        for (msg, expected) in [
            (r#"set -prompt "calm voice""#, "calm voice"),
            ("set -i bright", "bright"),
            ("set -instruction slow", "slow"),
            ("set prompt warm", "warm"),
            ("set instruction happy", "happy"),
        ] {
            let p = set_patch(msg);
            assert_eq!(p.get("prompt").and_then(|v| v.as_str()), Some(expected));
        }
        let neg = set_patch("set -p -2.5");
        assert_float(neg.get("pitch").unwrap(), -2.5);
        // Quoted prompt preserves spaces and stays a string.
        let quoted = set_patch(r#"set -prompt "a warm, slow narrator""#);
        assert_eq!(
            quoted.get("prompt").and_then(|v| v.as_str()),
            Some("a warm, slow narrator")
        );
    }

    #[test]
    fn parse_tts_set_reset_null_and_unknown_extras() {
        let p = set_patch(
            "set -v reset -r none -p unset -prompt null -temperature null -top_p reset",
        );
        assert_eq!(p.get("voice"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("rate"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("pitch"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("prompt"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("temperature"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("top_p"), Some(&serde_json::Value::Null));
        assert_eq!(p.get("v"), None);

        let extras = set_patch(
            r#"set -temperature 0.7 -top_p 0.9 -language en -flag true -tags ["a","b"] -opts {"x":1}"#,
        );
        assert_eq!(extras.get("temperature"), Some(&serde_json::json!(0.7)));
        assert_eq!(extras.get("top_p"), Some(&serde_json::json!(0.9)));
        assert_eq!(extras.get("language"), Some(&serde_json::json!("en")));
        assert_eq!(extras.get("flag"), Some(&serde_json::json!(true)));
        assert_eq!(
            extras.get("tags"),
            Some(&serde_json::json!(["a", "b"]))
        );
        assert_eq!(extras.get("opts"), Some(&serde_json::json!({"x": 1})));
    }

    #[test]
    fn parse_tts_set_normalizes_and_rejects_invalid_values() {
        assert_float(set_patch("set -r 0.1").get("rate").unwrap(), 0.25);
        assert_float(set_patch("set -s 9").get("rate").unwrap(), 4.0);
        assert_float(set_patch("set -p 100").get("pitch").unwrap(), 24.0);
        assert_float(set_patch("set -p -100").get("pitch").unwrap(), -24.0);

        for msg in [
            "set -v -1",
            "set -v 1.5",
            "set -v loud",
            "set voice -2",
            "set -r -1",
            "set -r 0",
            "set -r fast",
            "set rate NaN",
            "set -p NaN",
            "set -p inf",
            "set pitch nope",
            "set -prompt 123",
            "set -prompt true",
            "set -volume 1.5",
            "set volume -0.1",
            "set -v",
            "set -prompt",
            "set -v -r 1.2",
            "set -temperature",
            "set -v:",
        ] {
            match parse_tts_set(msg) {
                Some(Err(e)) => assert!(!e.is_empty(), "clear error for {msg:?}"),
                other => panic!("expected error for {msg:?}, got {other:?}"),
            }
        }
    }

    #[test]
    fn parse_tts_set_help_and_non_set_messages() {
        assert_eq!(parse_tts_set("set"), Some(Ok(TtsSetCommand::Help)));
        assert_eq!(parse_tts_set("  set   "), Some(Ok(TtsSetCommand::Help)));
        assert_eq!(parse_tts_set("SET"), Some(Ok(TtsSetCommand::Help)));

        for msg in [
            "hello",
            "-v 128 hello",
            "setlist",
            "setter x",
            "setting 1",
            "setter",
            "",
            "hello",
            "ttsset -v 1",
        ] {
            assert!(
                parse_tts_set(msg).is_none(),
                "expected None for non-set message {msg:?}"
            );
        }
    }

    #[test]
    fn build_tts_update_payload_wraps_patch_in_tts_namespace() {
        let patch = set_patch("set -v 128 -r 1.2");
        let payload = build_tts_update_payload("actor-uuid", &patch);
        assert_eq!(payload["uuid7"], "actor-uuid");
        assert_eq!(payload["patch"]["tts"]["voice"], 128);
        assert_float(&payload["patch"]["tts"]["rate"], 1.2);
        assert!(payload["patch"].get("tts-rs").is_none());
    }

    #[test]
    fn chat_actor_uuid_prefers_user_data_then_falls_back() {
        let chat = ChatMessage {
            user_uuid7: "fallback".into(),
            user_data: Some(UserData {
                uuid: "primary".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(chat_actor_uuid7(&chat).as_deref(), Some("primary"));
        let chat = ChatMessage {
            user_uuid7: "fallback".into(),
            ..Default::default()
        };
        assert_eq!(chat_actor_uuid7(&chat).as_deref(), Some("fallback"));
        let chat = ChatMessage::default();
        assert_eq!(chat_actor_uuid7(&chat), None);
    }

    #[test]
    fn resolve_voice_prefers_override_then_user_then_disk_then_memory() {
        // -v wins over everything.
        assert_eq!(resolve_voice(Some(250), Some(50), Some(100), Some(200)), 250);
        // No override -> the user's config voice wins over module/disk.
        assert_eq!(resolve_voice(None, Some(50), Some(100), Some(200)), 50);
        // No user value -> the FRESH disk value wins over the stale in-memory one.
        assert_eq!(resolve_voice(None, None, Some(100), Some(200)), 200);
        // Disk read failed -> fall back to the in-memory value.
        assert_eq!(resolve_voice(None, None, Some(100), None), 100);
    }

    #[test]
    fn resolve_voice_defaults_to_zero_and_clamps() {
        assert_eq!(resolve_voice(None, None, None, None), 0, "no value -> module default 0");
        assert_eq!(resolve_voice(Some(-7), None, None, None), 0, "negative clamps to 0");
        assert_eq!(resolve_voice(Some(9999), None, None, None), 903, "over clamps to the range");
        assert_eq!(resolve_voice(None, Some(9999), None, None), 903, "user value clamps too");
    }

    fn usermap(entries: &[(&str, &str)]) -> HashMap<String, String> {
        entries
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[test]
    fn parses_user_tts_voice_keys_and_types() {
        for json in [
            r#"{"voice":250}"#,
            r#"{"voice":"250"}"#,
            r#"{"v":250}"#,
            r#"{"v":"250"}"#,
            r#"{"speaker_id":250}"#,
            r#"{"speaker_id":"250"}"#,
        ] {
            assert_eq!(
                parse_user_tts_settings(&usermap(&[("tts", json)])).voice,
                Some(250),
                "expected voice from {json}"
            );
        }
        assert_eq!(
            parse_user_tts_settings(&usermap(&[("tts-rs", r#"{"voice":42}"#)])).voice,
            Some(42),
            "legacy tts-rs namespace is a fallback"
        );
        assert_eq!(
            parse_user_tts_settings(&usermap(&[
                ("tts", r#"{"voice":7}"#),
                ("tts-rs", r#"{"voice":42}"#),
            ]))
            .voice,
            Some(7),
            "tts namespace takes precedence over tts-rs"
        );
    }

    #[test]
    fn user_tts_ignores_malformed_and_invalid_values() {
        for json in ["not json", "[]", r#""str""#, r#"{"voice":-1}"#, r#"{"voice":"-1"}"#, r#"{"voice":true}"#] {
            let settings = parse_user_tts_settings(&usermap(&[("tts", json)]));
            assert_eq!(settings.voice, None, "voice ignored for {json}");
            assert_eq!(settings.volume, None, "volume ignored for {json}");
        }
        assert_eq!(parse_user_tts_settings(&usermap(&[])).voice, None);
    }

    #[test]
    fn parses_user_tts_volume_numbers_and_strings() {
        assert_eq!(
            parse_user_tts_settings(&usermap(&[("tts", r#"{"volume":0.5}"#)])).volume,
            Some(0.5)
        );
        assert_eq!(
            parse_user_tts_settings(&usermap(&[("tts", r#"{"volume":"0.25"}"#)])).volume,
            Some(0.25)
        );
        for json in [r#"{"volume":1.5}"#, r#"{"volume":-0.1}"#, r#"{"volume":"nan"}"#, r#"{"volume":true}"#] {
            assert_eq!(
                parse_user_tts_settings(&usermap(&[("tts", json)])).volume,
                None,
                "invalid volume ignored for {json}"
            );
        }
    }

    #[test]
    fn reads_user_config_from_user_data() {
        let ud = UserData {
            user_config: usermap(&[("tts", r#"{"voice":123,"volume":0.4}"#)]),
            ..Default::default()
        };
        let settings = user_tts_config(&ud);
        assert_eq!(settings.voice, Some(123));
        assert_eq!(settings.volume, Some(0.4));
        let empty = user_tts_config(&UserData::default());
        assert_eq!(empty, UserTtsSettings::default());
    }

    #[test]
    fn parses_user_tts_rate_pitch_prompt_and_extras() {
        let settings = parse_user_tts_settings(&usermap(&[(
            "tts",
            r#"{"rate":"1.5","pitch":-2,"prompt":"warm","temperature":0.7,"language":"en"}"#,
        )]));
        assert_eq!(settings.rate, Some(1.5));
        assert_eq!(settings.pitch, Some(-2.0));
        assert_eq!(settings.prompt.as_deref(), Some("warm"));
        assert_eq!(settings.extras.get("temperature"), Some(&serde_json::json!(0.7)));
        assert_eq!(settings.extras.get("language"), Some(&serde_json::json!("en")));
        assert!(!settings.extras.contains_key("rate"));
        assert!(!settings.extras.contains_key("prompt"));
        // `speed` and `instruction` aliases.
        let aliases = parse_user_tts_settings(&usermap(&[(
            "tts",
            r#"{"speed":2,"instruction":"happy"}"#,
        )]));
        assert_eq!(aliases.rate, Some(2.0));
        assert_eq!(aliases.prompt.as_deref(), Some("happy"));
        // Clamping.
        assert_eq!(
            parse_user_tts_settings(&usermap(&[("tts", r#"{"rate":9}"#)])).rate,
            Some(4.0)
        );
        assert_eq!(
            parse_user_tts_settings(&usermap(&[("tts", r#"{"rate":0.01}"#)])).rate,
            Some(0.25)
        );
        // Invalid values ignored.
        for json in [
            r#"{"rate":-1}"#,
            r#"{"rate":"nan"}"#,
            r#"{"rate":true}"#,
            r#"{"pitch":"inf"}"#,
            r#"{"pitch":false}"#,
            r#"{"prompt":123}"#,
            r#"{"prompt":""}"#,
        ] {
            let s = parse_user_tts_settings(&usermap(&[("tts", json)]));
            assert_eq!(s.rate, None, "rate ignored for {json}");
            assert_eq!(s.pitch, None, "pitch ignored for {json}");
            assert_eq!(s.prompt, None, "prompt ignored for {json}");
        }
    }

    #[test]
    fn resolve_render_settings_prefers_override_then_user_then_module() {
        let config = Config {
            rate: 0.8,
            pitch: Some(1.0),
            prompt: "module prompt".into(),
            ..Default::default()
        };
        let user = UserTtsSettings {
            rate: Some(1.5),
            pitch: Some(2.0),
            prompt: Some("user prompt".into()),
            extras: [("language".to_string(), serde_json::json!("en"))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let args = parse_tts("-r 2.5 -p 3 -prompt \"msg prompt\" -temperature 0.7 hi");
        let merged = resolve_render_settings(&args, &user, &config);
        assert_eq!(merged.rate, 2.5);
        assert_eq!(merged.pitch, Some(3.0));
        assert_eq!(merged.prompt.as_deref(), Some("msg prompt"));
        assert_eq!(merged.extras.get("language"), Some(&serde_json::json!("en")));
        assert_eq!(merged.extras.get("temperature"), Some(&serde_json::json!(0.7)));

        let no_args = parse_tts("hi");
        let from_user = resolve_render_settings(&no_args, &user, &config);
        assert_eq!(from_user.rate, 1.5);
        assert_eq!(from_user.pitch, Some(2.0));
        assert_eq!(from_user.prompt.as_deref(), Some("user prompt"));

        let defaults = resolve_render_settings(&no_args, &UserTtsSettings::default(), &config);
        assert_eq!(defaults.rate, 0.8);
        assert_eq!(defaults.pitch, Some(1.0));
        assert_eq!(defaults.prompt.as_deref(), Some("module prompt"));
        assert!(defaults.extras.is_empty());

        let empty_config = Config::default();
        let fallback =
            resolve_render_settings(&no_args, &UserTtsSettings::default(), &empty_config);
        assert_eq!(fallback.rate, 1.0);
        assert_eq!(fallback.pitch, None);
        assert_eq!(fallback.prompt, None);
    }

    #[test]
    fn build_generation_config_maps_speed_and_extra_settings() {
        let settings = RenderSettings {
            rate: 1.75,
            pitch: Some(-3.0),
            prompt: Some("warm narrator".into()),
            extras: [
                ("temperature".to_string(), serde_json::json!(0.7)),
                ("language".to_string(), serde_json::json!("en")),
            ]
            .into_iter()
            .collect(),
        };
        let gen = build_generation_config(42, &settings);
        assert_eq!(gen.sid, 42);
        assert!((gen.speed - 1.75).abs() < 1e-6);
        let extra = gen.extra.expect("extra map present");
        assert_eq!(extra.get("pitch"), Some(&serde_json::json!(-3.0)));
        assert_eq!(extra.get("prompt"), Some(&serde_json::json!("warm narrator")));
        assert_eq!(extra.get("temperature"), Some(&serde_json::json!(0.7)));
        assert_eq!(extra.get("language"), Some(&serde_json::json!("en")));

        let plain = RenderSettings {
            rate: 1.0,
            pitch: None,
            prompt: None,
            extras: Default::default(),
        };
        let gen = build_generation_config(0, &plain);
        assert!((gen.speed - 1.0).abs() < 1e-6);
        assert!(gen.extra.is_none());
    }

    #[test]
    fn config_rate_pitch_prompt_defaults_and_lenient_parse() {
        let c: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(c.rate, 1.0);
        assert_eq!(c.pitch, None);
        assert_eq!(c.prompt, "");
        let c: Config = serde_json::from_str(r#"{"rate":"2","pitch":"-1.5","prompt":"calm"}"#).unwrap();
        assert_eq!(c.rate, 2.0);
        assert_eq!(c.pitch, Some(-1.5));
        assert_eq!(c.prompt, "calm");
    }

    #[test]
    fn config_v_accepts_a_number_or_a_string() {
        let n: Config = serde_json::from_str(r#"{"v": 250}"#).unwrap();
        assert_eq!(n.v, Some(250));
        let s: Config = serde_json::from_str(r#"{"v": "250"}"#).unwrap();
        assert_eq!(s.v, Some(250), "a string id from the editor still parses");
        let blank: Config = serde_json::from_str(r#"{"v": ""}"#).unwrap();
        assert_eq!(blank.v, None, "blank falls back to the module default");
    }

    #[test]
    fn load_config_migrates_the_legacy_speaker_id_into_v_and_drops_it() {
        let dir = std::env::temp_dir().join(format!("ckt-tts-load-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(&path, r#"{"module_specific":{"speaker_id":42}}"#).unwrap();
        let (config, _) = load_config(&path);
        assert_eq!(config.v, Some(42), "legacy speaker_id migrated into v");
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(root["module_specific"]["v"], 42, "v persisted");
        assert!(
            root["module_specific"].get("speaker_id").is_none(),
            "legacy speaker_id dropped"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_config_sets_v_and_drops_the_legacy_speaker_id() {
        let dir = std::env::temp_dir().join(format!("ckt-tts-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            r#"{"module_name":"tts-rs","module_specific":{"model":"m","speaker_id":42}}"#,
        )
        .unwrap();
        write_config(&path, 43);
        let root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(root["module_specific"]["v"], 43, "v written");
        assert_eq!(root["module_specific"]["model"], "m", "other keys preserved");
        assert_eq!(root["module_name"], "tts-rs", "top level preserved");
        assert!(
            root["module_specific"].get("speaker_id").is_none(),
            "legacy speaker_id removed"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
