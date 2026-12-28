//! Configuration: defaults, per-engine profiles, load/save, migration.
//!
//! Ports the config half of `kaman_core.py` (`CONFIG_DEFAULTS`,
//! `default_profiles`, `_sync_active_profile`, `switch_provider`,
//! `_ensure_profiles`, `load_config`, `save_config`, `reset_settings`,
//! `validate_config`, `config_dir`).
//!
//! The on-disk shape is deliberately identical to the Python app's: secret
//! fields carry the `dpapi:` / `b64:` prefixes, profiles are nested per
//! engine, and the write is atomic (tmp + rename). The *folder* is not — the
//! rebrand moved it from `kaman-ai-translator` to `tarjoman`, so a config the
//! Python app wrote is not picked up until the user points `TARJOMAN_CONFIG_DIR`
//! (or `KAMAN_CONFIG_DIR`, still honoured) at it.
//!
//! **Tunnel note:** `CONFIG_DEFAULTS` in Python also carries a `tunnel`
//! key. It is dropped here; because serde ignores unknown fields, an old
//! config that still has `tunnel` loads fine and simply loses the key on
//! the next save.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Deserializer, Serialize};

use crate::i18n::msg;
use crate::secrets::{encrypt_secret, is_encrypted, try_decrypt_secret};
use crate::types::Lang;

pub const APP_NAME: &str = "tarjoman";
/// 3.7.0 continues the Python line (3.6.18) — config-compatible on purpose.
pub const APP_VERSION: &str = "3.7.0";

/// Global cap on concurrent model requests, across chunks *and* parallel
/// pages. Raising it does not change the request count, only how many waits
/// overlap; 3 keeps the quota from burning.
pub const MAX_PARALLEL_REQUESTS: usize = 3;

pub const GEMINI_DEFAULT_MODEL: &str = "gemini-4-hydrogen";
pub const OPENAI_LOOPBACK_BASE_URL: &str = "http://localhost:11434/v1";

pub const ANTHROPIC_API_BASE_URL: &str = "https://api.anthropic.com";
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";
pub const ANTHROPIC_DEFAULT_MODEL: &str = "claude-sonnet-5-5";
pub const ANTHROPIC_DEFAULT_MAX_TOKENS: u32 = 8192;
pub const ANTHROPIC_PRICES_AS_OF: &str = "2026-12-02";
/// A scanned page carries no text; one page image is roughly this many input
/// tokens.
pub const ANTHROPIC_SCANNED_PAGE_TOKENS: u32 = 1600;

/// USD per million tokens (input, output), checked 2026-12-02. The estimate
/// is rough, never a bill.
pub const ANTHROPIC_PRICES_PER_MTOK: &[(&str, f64, f64)] = &[
    ("claude-opus-5-5", 4.00, 20.00),
    ("claude-sonnet-5-5", 2.00, 10.00),
    ("claude-haiku-5-5", 0.10, 0.50),
    ("claude-fable-5-2", 8.00, 40.00),
    ("claude-opus-5", 5.00, 25.00),
    ("claude-sonnet-5", 2.00, 10.00),
    ("claude-sonnet-4.5", 3.00, 15.00),
    ("claude-haiku-4.5", 1.00, 5.00),
    ("claude-opus-4.5", 5.00, 25.00),
    ("claude-opus-4.1", 15.00, 75.00),
    ("claude-opus-4", 15.00, 75.00),
];

pub fn anthropic_prices(model: &str) -> Option<(f64, f64)> {
    ANTHROPIC_PRICES_PER_MTOK
        .iter()
        .find(|(m, _, _)| *m == model)
        .map(|(_, i, o)| (*i, *o))
}

/// Models the app shipped as a Gemini default at some point. A profile left
/// on any of them is upgraded to the current default on startup; an unknown
/// custom model the user typed deliberately is left alone.
pub const LEGACY_GEMINI_MODELS: &[&str] = &[
    "",
    "gemini-2.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
];

pub fn is_legacy_gemini_model(model: Option<&str>) -> bool {
    let Some(model) = model else { return true };
    let name = model.trim().to_ascii_lowercase();
    let name = name.strip_prefix("models/").unwrap_or(&name);
    LEGACY_GEMINI_MODELS.contains(&name)
}

// --------------------------------------------------------------------------
// Providers / themes
// --------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    #[default]
    Gemini,
    OpenAi,
    Anthropic,
}

impl Provider {
    pub const ALL: [Provider; 3] = [Provider::Gemini, Provider::OpenAi, Provider::Anthropic];

    pub fn as_str(self) -> &'static str {
        match self {
            Provider::Gemini => "gemini",
            Provider::OpenAi => "openai",
            Provider::Anthropic => "anthropic",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value.trim() {
            "openai" => Provider::OpenAi,
            "anthropic" => Provider::Anthropic,
            _ => Provider::Gemini,
        }
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Provider {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(d)?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    #[default]
    System,
    Dark,
    Light,
}

impl Theme {
    pub fn as_str(self) -> &'static str {
        match self {
            Theme::System => "system",
            Theme::Dark => "dark",
            Theme::Light => "light",
        }
    }

    pub fn parse(value: &str) -> Self {
        match value.trim() {
            "dark" => Theme::Dark,
            "light" => Theme::Light,
            _ => Theme::System,
        }
    }
}

impl fmt::Display for Theme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Theme {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Self::parse(&String::deserialize(d)?))
    }
}

// --------------------------------------------------------------------------
// Paths
// --------------------------------------------------------------------------

static CONFIG_BASE_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Where the app looks for its config. `TARJOMAN_CONFIG_DIR` wins, then an
/// explicit [`set_config_base`], then (under a test runner) a throwaway
/// temp folder, then the platform default.
///
/// The test-runner redirect exists because of the 3.6.17 lost-key bug: a
/// settings-save test wrote its synthetic config over the real
/// `config.json` and wiped every stored key. `cfg!(test)` plus
/// `TARJOMAN_TEST_MODE=1` is the signal the shipped app never sets.
#[derive(Debug, Clone)]
pub struct Paths {
    base: PathBuf,
}

impl Paths {
    pub fn from_base(base: impl Into<PathBuf>) -> Self {
        Paths { base: base.into() }
    }

    /// The platform default (see [`config_base`]).
    pub fn default_paths() -> Self {
        Paths::from_base(config_base())
    }

    /// A throwaway directory, for tests that must not share state.
    pub fn temp() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "tarjoman-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&dir);
        Paths::from_base(dir)
    }

    pub fn base(&self) -> &Path {
        &self.base
    }

    pub fn config_dir(&self) -> PathBuf {
        let folder = self.base.join(APP_NAME);
        if std::fs::create_dir_all(&folder).is_ok() {
            folder
        } else {
            // Even the folder is unwritable: fall back to the temp dir so a
            // read-only install still works.
            std::env::temp_dir().join(APP_NAME)
        }
    }

    pub fn config_file(&self) -> PathBuf {
        self.config_dir().join("config.json")
    }

    pub fn jobs_dir(&self) -> PathBuf {
        let folder = self.config_dir().join("jobs");
        let _ = std::fs::create_dir_all(&folder);
        folder
    }

    /// Assets bundled next to the executable (icons, fonts, indicator gifs).
    pub fn resource_path(&self, name: &str) -> PathBuf {
        if let Ok(dir) = std::env::var("TARJOMAN_ASSETS") {
            return Path::new(&dir).join(name);
        }
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        exe_dir.join(name)
    }
}

pub fn test_mode() -> bool {
    cfg!(test) || std::env::var("TARJOMAN_TEST_MODE").as_deref() == Ok("1")
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let key = "USERPROFILE";
    #[cfg(not(windows))]
    let key = "HOME";
    std::env::var_os(key)
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

pub fn config_base() -> PathBuf {
    if let Ok(dir) = std::env::var("TARJOMAN_CONFIG_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    // The Python app's name for the same variable. Kept so a user who already
    // exports `KAMAN_CONFIG_DIR` keeps pointing the rebranded app at the same
    // folder instead of silently falling back to the default.
    if let Ok(dir) = std::env::var("KAMAN_CONFIG_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(guard) = CONFIG_BASE_OVERRIDE.lock() {
        if let Some(p) = guard.as_ref() {
            return p.clone();
        }
    }
    if test_mode() {
        // Never touch the owner's real config under a test runner.
        return std::env::temp_dir().join("tarjoman-test");
    }
    #[cfg(windows)]
    if let Ok(appdata) = std::env::var("APPDATA") {
        if !appdata.is_empty() {
            return PathBuf::from(appdata);
        }
    }
    #[cfg(not(windows))]
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg);
        }
    }
    if let Some(home) = home_dir() {
        #[cfg(windows)]
        return home.join("AppData").join("Roaming");
        #[cfg(not(windows))]
        return home.join(".config");
    }
    std::env::temp_dir()
}

/// Test/CLI hook: pin the config base for this process.
pub fn set_config_base(path: Option<PathBuf>) {
    if let Ok(mut guard) = CONFIG_BASE_OVERRIDE.lock() {
        *guard = path;
    }
}

pub fn config_dir() -> PathBuf {
    Paths::default_paths().config_dir()
}

pub fn config_file_path() -> PathBuf {
    Paths::default_paths().config_file()
}

pub fn jobs_dir() -> PathBuf {
    Paths::default_paths().jobs_dir()
}

// --------------------------------------------------------------------------
// Profiles
// --------------------------------------------------------------------------

/// One engine's memory: key, server address and model of its own.
///
/// `None` means "absent", which is semantically distinct from `Some("")`
/// throughout the migration code (Python's `if key in slot`), so the
/// optional fields are preserved rather than flattened to empty strings.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    #[serde(default)]
    pub api_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_url: Option<String>,
}

impl Profile {
    pub fn base_url_or(&self, fallback: &str) -> String {
        self.base_url
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback)
            .to_string()
    }

    pub fn model_or(&self, fallback: &str) -> String {
        self.model
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback)
            .to_string()
    }

    /// True when nothing has ever been stored for this engine.
    fn is_unset(&self) -> bool {
        self.api_key.is_empty()
            && self.base_url.is_none()
            && self.proxy.is_none()
            && self.model.is_none()
            && self.base_mode.is_none()
            && self.key_url.is_none()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Profiles {
    #[serde(default)]
    pub gemini: Profile,
    #[serde(default)]
    pub openai: Profile,
    #[serde(default)]
    pub anthropic: Profile,
}

impl Profiles {
    pub fn get(&self, provider: Provider) -> &Profile {
        match provider {
            Provider::Gemini => &self.gemini,
            Provider::OpenAi => &self.openai,
            Provider::Anthropic => &self.anthropic,
        }
    }

    pub fn get_mut(&mut self, provider: Provider) -> &mut Profile {
        match provider {
            Provider::Gemini => &mut self.gemini,
            Provider::OpenAi => &mut self.openai,
            Provider::Anthropic => &mut self.anthropic,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (Provider, &Profile)> {
        [
            (Provider::Gemini, &self.gemini),
            (Provider::OpenAi, &self.openai),
            (Provider::Anthropic, &self.anthropic),
        ]
        .into_iter()
    }
}

/// Per-engine defaults, ported from `default_profiles()`.
impl Default for Profiles {
    fn default() -> Self {
        Profiles {
            gemini: Profile {
                api_key: String::new(),
                base_url: Some(String::new()),
                proxy: Some(String::new()),
                model: Some(GEMINI_DEFAULT_MODEL.to_string()),
                base_mode: None,
                key_url: Some(String::new()),
            },
            openai: Profile {
                api_key: String::new(),
                base_url: Some(OPENAI_LOOPBACK_BASE_URL.to_string()),
                proxy: None,
                model: Some(String::new()),
                base_mode: None,
                key_url: Some(String::new()),
            },
            anthropic: Profile {
                api_key: String::new(),
                base_url: Some(ANTHROPIC_API_BASE_URL.to_string()),
                proxy: None,
                model: Some(ANTHROPIC_DEFAULT_MODEL.to_string()),
                base_mode: Some("default".to_string()),
                key_url: Some(String::new()),
            },
        }
    }
}

// --------------------------------------------------------------------------
// Config
// --------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    #[serde(default)]
    pub api_key: String,
    pub provider: Provider,
    /// `default` (direct Anthropic endpoint) | `custom` (user gateway).
    pub anthropic_base_mode: String,
    pub base_url: String,
    pub gemini_proxy: String,
    /// 1 = the current Gemini endpoint handling. 0 marks a config saved
    /// before the setting existed, which triggers a one-time migration.
    pub gemini_endpoint_version: u32,
    pub model: String,
    /// One of the 12 keys in [`crate::directions`].
    pub direction: String,
    pub ui_lang: Lang,
    pub profiles: Profiles,
    pub theme: Theme,
    pub temperature: f64,
    pub chunk_max_chars: usize,
    pub context_tail_chars: usize,
    pub request_delay_sec: u64,
    /// (a) local structure analysis on file open
    pub structure_auto: bool,
    /// (b) deep AI pass, one request per book, cached
    pub structure_ai: bool,
    /// (c) show the editable template in settings
    pub structure_editor: bool,
    /// `max` (two-pass + glossary + verification) | `fast` (single pass).
    pub quality_mode: String,
    /// Gemini model fallback is allowed but always reported explicitly.
    pub gemini_fallback: bool,
    /// Key-page URL of the active engine. Not part of `CONFIG_DEFAULTS` in
    /// Python (it is derived from the profile); kept here for convenience.
    #[serde(default, skip)]
    pub key_url: String,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            api_key: String::new(),
            provider: Provider::Gemini,
            anthropic_base_mode: "default".to_string(),
            base_url: OPENAI_LOOPBACK_BASE_URL.to_string(),
            gemini_proxy: String::new(),
            gemini_endpoint_version: 1,
            model: GEMINI_DEFAULT_MODEL.to_string(),
            direction: "en2fa".to_string(),
            ui_lang: Lang::Fa,
            profiles: Profiles::default(),
            theme: Theme::System,
            temperature: 0.1,
            chunk_max_chars: 6000,
            context_tail_chars: 1200,
            request_delay_sec: 0,
            structure_auto: true,
            structure_ai: true,
            structure_editor: true,
            quality_mode: "max".to_string(),
            gemini_fallback: true,
            key_url: String::new(),
        }
    }
}

impl Config {
    /// The active engine's profile.
    pub fn profile(&self) -> &Profile {
        self.profiles.get(self.provider)
    }

    pub fn profile_mut(&mut self) -> &mut Profile {
        self.profiles.get_mut(self.provider)
    }

    pub fn quality_mode(&self) -> crate::types::QualityMode {
        crate::types::QualityMode::parse_lenient(&self.quality_mode)
    }

    pub fn set_quality_mode(&mut self, mode: crate::types::QualityMode) {
        self.quality_mode = mode.as_str().to_string();
    }

    /// Load from the platform default config location.
    pub fn load() -> Self {
        load_config_at(&Paths::default_paths())
    }

    /// Load from an explicit config base — the form used by tests, the CLI
    /// and any caller that is not the GUI.
    pub fn load_at(paths: &Paths) -> Self {
        load_config_at(paths)
    }

    pub fn save(&self) -> std::io::Result<()> {
        save_config_at(self, &Paths::default_paths())
    }

    pub fn save_at(&self, paths: &Paths) -> std::io::Result<()> {
        save_config_at(self, paths)
    }
}

/// Write the flat (active-engine) values into that engine's profile.
///
/// Python needed an explicit `copy.deepcopy` here because a shallow dict
/// copy shared the profiles dict with the defaults; Rust's `clone()` is a
/// deep clone, so the pollution bug cannot recur.
pub fn sync_active_profile(cfg: &mut Config) {
    let Config {
        api_key,
        base_url,
        model,
        key_url,
        gemini_proxy,
        anthropic_base_mode,
        provider,
        profiles,
        ..
    } = cfg;
    let slot = profiles.get_mut(*provider);
    slot.api_key = api_key.clone();
    slot.base_url = Some(base_url.clone());
    slot.model = Some(model.clone());
    slot.key_url = Some(key_url.clone());
    if *provider == Provider::Gemini {
        slot.proxy = Some(gemini_proxy.clone());
    }
    if *provider == Provider::Anthropic {
        slot.base_mode = Some(anthropic_base_mode.clone());
    }
}

/// Swap engines: the current values are stored in the outgoing engine's
/// profile and the incoming engine's stored values are loaded into the flat
/// fields — so nothing (key / address / model) leaks between engines, and
/// coming back restores exactly what was there.
pub fn switch_provider(cfg: &mut Config, new_provider: Provider) {
    sync_active_profile(cfg);
    let (api_key, base_url, model, key_url, proxy, base_mode) = {
        // The INCOMING engine's stored values, not the outgoing one's.
        let slot = cfg.profiles.get_mut(new_provider);
        (
            slot.api_key.clone(),
            slot.base_url.clone().unwrap_or_default(),
            slot.model.clone().unwrap_or_default(),
            slot.key_url.clone().unwrap_or_default(),
            slot.proxy.clone().unwrap_or_default(),
            slot.base_mode
                .clone()
                .unwrap_or_else(|| "default".to_string()),
        )
    };
    cfg.provider = new_provider;
    cfg.api_key = api_key;
    cfg.base_url = base_url;
    cfg.model = model;
    cfg.key_url = key_url;
    if new_provider == Provider::Gemini {
        cfg.gemini_proxy = proxy;
    }
    if new_provider == Provider::Anthropic {
        cfg.anthropic_base_mode = base_mode;
    }
}

/// Fill profiles out from stored data; the current flat values migrate in
/// as the active engine's profile (the legacy no-profiles shape).
pub fn ensure_profiles(cfg: &mut Config, stored: Option<&Profiles>) {
    let mut profiles = Profiles::default();

    if let Some(sp) = stored {
        for (provider, src) in sp.iter() {
            let dst = profiles.get_mut(provider);
            // `if key in slot` in Python: an absent key keeps the default.
            dst.api_key = src.api_key.clone();
            if src.base_url.is_some() {
                dst.base_url = src.base_url.clone();
            }
            if src.proxy.is_some() {
                dst.proxy = src.proxy.clone();
            }
            if src.model.is_some() {
                dst.model = src.model.clone();
            }
            if src.base_mode.is_some() {
                dst.base_mode = src.base_mode.clone();
            }
            if src.key_url.is_some() {
                dst.key_url = src.key_url.clone();
            }
        }
    }

    // A config with no stored Gemini proxy inherits the flat field.
    let gemini_stored_has_proxy = stored.map(|s| s.gemini.proxy.is_some()).unwrap_or(false);
    if !gemini_stored_has_proxy && !cfg.gemini_proxy.is_empty() {
        profiles.gemini.proxy = Some(cfg.gemini_proxy.clone());
    }

    // Gemini used to ignore Base URL; old loopback values usually belonged
    // to the OpenAI engine, so don't route Gemini at that server while
    // migrating.
    if cfg.gemini_endpoint_version != 1 {
        if let Some(host) = url_hostname(profiles.gemini.base_url.as_deref().unwrap_or("")) {
            if matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1") {
                profiles.gemini.base_url = Some(String::new());
                if cfg.provider == Provider::Gemini {
                    cfg.base_url = String::new();
                }
            }
        }
        cfg.gemini_endpoint_version = 1;
    }

    // The old OpenAI-compatible default must not become Gemini's endpoint.
    if trim_slashes(profiles.gemini.base_url.as_deref().unwrap_or("")) == OPENAI_LOOPBACK_BASE_URL {
        profiles.gemini.base_url = Some(String::new());
    }
    if cfg.provider == Provider::Gemini && trim_slashes(&cfg.base_url) == OPENAI_LOOPBACK_BASE_URL {
        cfg.base_url = String::new();
    }

    // Anthropic: a blank or loopback address means the direct endpoint; a
    // stored custom gateway is kept.
    let anthropic_base = profiles
        .anthropic
        .base_url
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_string();
    if trim_slashes(&anthropic_base).is_empty()
        || trim_slashes(&anthropic_base) == OPENAI_LOOPBACK_BASE_URL
    {
        profiles.anthropic.base_url = Some(ANTHROPIC_API_BASE_URL.to_string());
    }
    if cfg.provider == Provider::Anthropic {
        let flat = cfg.base_url.trim().to_string();
        if trim_slashes(&flat).is_empty() || trim_slashes(&flat) == OPENAI_LOOPBACK_BASE_URL {
            cfg.base_url = ANTHROPIC_API_BASE_URL.to_string();
        }
    }

    // Base URL mode: derive it from the stored address when the field is
    // absent. A custom gateway means custom, anything else means direct.
    // (Check the *stored* slot, not the merged value.)
    let stored_has_base_mode = stored
        .and_then(|s| s.anthropic.base_mode.as_ref())
        .is_some();
    if !stored_has_base_mode {
        let current = profiles
            .anthropic
            .base_url
            .as_deref()
            .unwrap_or("")
            .trim_end_matches('/')
            .to_string();
        profiles.anthropic.base_mode =
            Some(if current.is_empty() || current == ANTHROPIC_API_BASE_URL {
                "default".to_string()
            } else {
                "custom".to_string()
            });
    }
    if cfg.provider == Provider::Anthropic {
        cfg.anthropic_base_mode = profiles
            .anthropic
            .base_mode
            .clone()
            .unwrap_or_else(|| "default".to_string());
    }

    // Upgrade a Gemini profile left on any known legacy model.
    if is_legacy_gemini_model(profiles.gemini.model.as_deref()) {
        profiles.gemini.model = Some(GEMINI_DEFAULT_MODEL.to_string());
    }
    if cfg.provider == Provider::Gemini && is_legacy_gemini_model(Some(cfg.model.as_str())) {
        cfg.model = GEMINI_DEFAULT_MODEL.to_string();
    }

    let gemini_proxy = profiles.gemini.proxy.clone().unwrap_or_default();
    cfg.profiles = profiles;
    if cfg.provider == Provider::Gemini {
        cfg.gemini_proxy = gemini_proxy;
    }
    // The active engine's key-page URL, before the final sync so a stored
    // value is not overwritten by "".
    let key_url = cfg.profile().key_url.clone().unwrap_or_default();
    cfg.key_url = key_url;
    sync_active_profile(cfg);
}

/// Decrypt without crashing: a key built on another account/machine (a
/// copied config) must not block startup — return empty so the user can
/// re-enter it.
pub fn safe_decrypt(stored: &str) -> String {
    try_decrypt_secret(stored).unwrap_or_default()
}

fn trim_slashes(value: &str) -> &str {
    value.trim_end_matches('/')
}

/// `urllib.parse.urlparse(...).hostname`, minus the port and brackets.
fn url_hostname(url: &str) -> Option<String> {
    let url = url.trim();
    if url.is_empty() {
        return None;
    }
    let rest = match url.find("://") {
        Some(i) => &url[i + 3..],
        None => url,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(stripped) = hostport.strip_prefix('[') {
        match stripped.find(']') {
            Some(i) => &stripped[..i],
            None => stripped,
        }
    } else {
        match hostport.find(':') {
            Some(i) => &hostport[..i],
            None => hostport,
        }
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_ascii_lowercase())
    }
}

/// Load the config, migrating whatever it finds. Never fails: an
/// unreadable/corrupt file yields the defaults (and is set aside as
/// `config.json.corrupt.bak` so the encrypted key stays recoverable).
pub fn load_config_at(paths: &Paths) -> Config {
    let mut cfg = Config::default();
    let path = paths.config_file();

    let file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(_) => {
            ensure_profiles(&mut cfg, None);
            return cfg;
        }
    };
    let value: serde_json::Value = match serde_json::from_reader(std::io::BufReader::new(file)) {
        Ok(v) => v,
        Err(_) => {
            // Corrupt: set it aside, keep the defaults.
            let backup = corrupt_backup_path(&path);
            let _ = std::fs::rename(&path, &backup);
            ensure_profiles(&mut cfg, None);
            return cfg;
        }
    };

    let Some(obj) = value.as_object() else {
        ensure_profiles(&mut cfg, None);
        return cfg;
    };

    // Migrate a config saved before `gemini_endpoint_version` existed.
    let migrated_endpoint = !obj.contains_key("gemini_endpoint_version");

    // Only keys the app knows about are applied; unknown ones (`tunnel`
    // among them) are ignored and dropped on the next save. A field whose
    // value has the wrong type keeps its default instead of failing the
    // whole load.
    take(obj, "api_key", &mut cfg.api_key);
    take(obj, "provider", &mut cfg.provider);
    take(obj, "anthropic_base_mode", &mut cfg.anthropic_base_mode);
    take(obj, "base_url", &mut cfg.base_url);
    take(obj, "gemini_proxy", &mut cfg.gemini_proxy);
    take(
        obj,
        "gemini_endpoint_version",
        &mut cfg.gemini_endpoint_version,
    );
    take(obj, "model", &mut cfg.model);
    take(obj, "direction", &mut cfg.direction);
    take(obj, "ui_lang", &mut cfg.ui_lang);
    take(obj, "theme", &mut cfg.theme);
    take(obj, "temperature", &mut cfg.temperature);
    take(obj, "chunk_max_chars", &mut cfg.chunk_max_chars);
    take(obj, "context_tail_chars", &mut cfg.context_tail_chars);
    take(obj, "request_delay_sec", &mut cfg.request_delay_sec);
    take(obj, "structure_auto", &mut cfg.structure_auto);
    take(obj, "structure_ai", &mut cfg.structure_ai);
    take(obj, "structure_editor", &mut cfg.structure_editor);
    take(obj, "quality_mode", &mut cfg.quality_mode);
    take(obj, "gemini_fallback", &mut cfg.gemini_fallback);
    if migrated_endpoint {
        cfg.gemini_endpoint_version = 0;
    }

    let raw_key = obj
        .get("api_key")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let raw_proxy = obj
        .get("gemini_proxy")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    cfg.gemini_proxy = if is_encrypted(&raw_proxy) {
        safe_decrypt(&raw_proxy)
    } else {
        raw_proxy
    };

    let stored_profiles: Option<Profiles> = obj
        .get("profiles")
        .and_then(|v| serde_json::from_value::<Profiles>(v.clone()).ok());

    // Decrypt every stored secret.
    let stored_profiles = stored_profiles.map(|mut sp| {
        for (_, slot) in sp.iter_mut_name() {
            slot.api_key = safe_decrypt(&slot.api_key);
            if let Some(proxy) = slot.proxy.take() {
                slot.proxy = Some(if is_encrypted(&proxy) {
                    safe_decrypt(&proxy)
                } else {
                    proxy
                });
            }
        }
        sp
    });

    let stored_gemini_model = stored_profiles
        .as_ref()
        .and_then(|sp| sp.gemini.model.clone())
        .filter(|m| !m.is_empty());
    let flat_model_before = cfg.model.clone();

    ensure_profiles(&mut cfg, stored_profiles.as_ref());

    // Persist the Gemini model migration straight away, so someone who
    // drops the new version over an old install doesn't stay on the old
    // model.
    let gemini_model_migrated = (stored_gemini_model.is_some()
        && is_legacy_gemini_model(stored_gemini_model.as_deref()))
        || (cfg.provider == Provider::Gemini
            && is_legacy_gemini_model(Some(flat_model_before.as_str()))
            && !flat_model_before.is_empty()
            && cfg.model == GEMINI_DEFAULT_MODEL);

    if (!raw_key.is_empty() && !is_encrypted(&raw_key))
        || migrated_endpoint
        || gemini_model_migrated
    {
        cfg.api_key = if !raw_key.is_empty() && !is_encrypted(&raw_key) {
            raw_key.clone()
        } else {
            safe_decrypt(&raw_key)
        };
        let _ = save_config_at(&cfg, paths);
    } else {
        cfg.api_key = safe_decrypt(&raw_key);
    }

    sync_active_profile(&mut cfg);
    cfg
}

/// Apply one config key from the raw JSON, tolerating both an absent key
/// and a wrong-typed value.
fn take<T: serde::de::DeserializeOwned>(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    out: &mut T,
) {
    if let Some(value) = obj.get(key) {
        if let Ok(parsed) = serde_json::from_value::<T>(value.clone()) {
            *out = parsed;
        }
    }
}

fn corrupt_backup_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".corrupt.bak");
    PathBuf::from(name)
}

/// Encrypt the secrets and write the config atomically (tmp + rename).
///
/// Profiles the incoming config does not carry are merged back in from
/// disk: a defaults-shaped config used to erase the other engines' saved
/// key / Base URL / model on save. A field the user deliberately cleared
/// is present as `""` and is respected; an absent one keeps its stored
/// value.
pub fn save_config_at(cfg: &Config, paths: &Paths) -> std::io::Result<()> {
    let mut disk = cfg.clone();
    sync_active_profile(&mut disk);
    disk.api_key = encrypt_secret(&disk.api_key);
    disk.gemini_proxy = encrypt_secret(&disk.gemini_proxy);
    for (_, slot) in disk.profiles.iter_mut_name() {
        slot.api_key = encrypt_secret(&slot.api_key);
        if let Some(proxy) = slot.proxy.take() {
            slot.proxy = Some(encrypt_secret(&proxy));
        }
    }

    let mut value = serde_json::to_value(&disk.profiles)?;
    if let (Some(profiles_out), Some(stored)) = (
        value.as_object_mut(),
        read_stored_profiles(&paths.config_file()),
    ) {
        for (name, slot) in stored {
            match profiles_out.get_mut(name.as_str()) {
                None => {
                    profiles_out.insert(name.clone(), slot.clone());
                }
                Some(existing) => {
                    if let (Some(existing), Some(slot)) =
                        (existing.as_object_mut(), slot.as_object())
                    {
                        for (key, val) in slot {
                            if !existing.contains_key(key) {
                                existing.insert(key.clone(), val.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    let mut doc = serde_json::to_value(&disk)?;
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("profiles".to_string(), value);
    }

    let path = paths.config_file();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let text = serde_json::to_string_pretty(&doc)?;
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

fn read_stored_profiles(path: &Path) -> Option<Vec<(String, serde_json::Value)>> {
    let file = std::fs::File::open(path).ok()?;
    let value: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(file)).ok()?;
    let profiles = value.get("profiles")?.as_object()?;
    Some(
        profiles
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    )
}

/// Reset everything to defaults, but keep each engine's API key, server
/// address, key-page URL, Gemini proxy and Anthropic base mode, so a reset
/// does not cost the user their access. Models go back to their engine
/// default; theme and language too.
pub fn reset_settings(old: &Config) -> Config {
    let mut fresh = Config::default();
    let mut profiles = Profiles::default();

    for (provider, stored) in old.profiles.iter() {
        let slot = profiles.get_mut(provider);
        slot.api_key = stored.api_key.clone();
        if stored.base_url.is_some() {
            slot.base_url = stored.base_url.clone();
        }
        if stored.key_url.is_some() {
            slot.key_url = stored.key_url.clone();
        }
        if stored.proxy.is_some() {
            slot.proxy = stored.proxy.clone();
        }
        if stored.base_mode.is_some() {
            slot.base_mode = stored.base_mode.clone();
        }
    }

    // Legacy / no-profiles shape: preserve the active engine's flat values.
    // Every engine always has a slot here, so "no stored entry" is the
    // nothing-typed case — a flat-shaped config would otherwise lose its key
    // on reset, which is the whole point of this branch.
    let active_slot = old.profiles.get(old.provider);
    if active_slot.is_unset() {
        let slot = profiles.get_mut(old.provider);
        slot.api_key = old.api_key.clone();
        slot.base_url = Some(old.base_url.clone());
        slot.key_url = Some(old.key_url.clone());
        if old.provider == Provider::Gemini {
            slot.proxy = Some(old.gemini_proxy.clone());
        }
        if old.provider == Provider::Anthropic {
            slot.base_mode = Some(old.anthropic_base_mode.clone());
        }
    }

    profiles.gemini.model = Some(GEMINI_DEFAULT_MODEL.to_string());
    fresh.provider = Provider::Gemini;
    fresh.api_key = profiles.gemini.api_key.clone();
    fresh.base_url = profiles.gemini.base_url.clone().unwrap_or_default();
    fresh.model = GEMINI_DEFAULT_MODEL.to_string();
    fresh.key_url = profiles.gemini.key_url.clone().unwrap_or_default();
    fresh.gemini_proxy = profiles.gemini.proxy.clone().unwrap_or_default();
    fresh.anthropic_base_mode = profiles
        .anthropic
        .base_mode
        .clone()
        .unwrap_or_else(|| "default".to_string());
    fresh.profiles = profiles;
    sync_active_profile(&mut fresh);
    fresh
}

/// A localised error message, or `None` when the configuration is sound.
pub fn validate_config(cfg: &Config) -> Option<String> {
    match cfg.provider {
        Provider::OpenAi => {
            if cfg.base_url.trim().is_empty() {
                return Some(msg("base_url_empty"));
            }
            None
        }
        Provider::Anthropic => {
            if cfg.api_key.trim().is_empty() {
                return Some(msg("anthropic_key_empty"));
            }
            if cfg.anthropic_base_mode == "default" {
                return None; // direct endpoint, nothing to validate
            }
            let base_url = cfg.base_url.trim();
            if base_url.is_empty() {
                return Some(msg("anthropic_base_url_empty"));
            }
            match url_hostname(base_url) {
                Some(host) if !host.is_empty() && has_http_scheme(base_url) => None,
                _ => Some(msg("anthropic_base_url_invalid")),
            }
        }
        Provider::Gemini => {
            if cfg.api_key.trim().is_empty() {
                return Some(msg("gemini_key_empty"));
            }
            let proxy = cfg.gemini_proxy.trim();
            if !proxy.is_empty() {
                let valid = url_hostname(proxy).is_some() && has_http_scheme(proxy);
                if !valid {
                    return Some(msg("gemini_proxy_invalid"));
                }
            }
            None
        }
    }
}

fn has_http_scheme(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// The page where the user obtains a key for the active engine — Python's
/// `KEY_PAGE_URLS` table; OpenAI's entry is the editable profile field
/// instead of the fixed table (flat `key_url` as the legacy fallback).
pub fn key_page_url_for(cfg: &Config) -> String {
    match cfg.provider {
        Provider::OpenAi => {
            let slot = cfg.profiles.get(Provider::OpenAi);
            let stored = slot.key_url.as_deref().unwrap_or("");
            // Python's `slot.get("key_url") or cfg.get("key_url") or ""`:
            // the first *non-empty* value wins, then it is trimmed.
            let chosen = if stored.is_empty() {
                cfg.key_url.as_str()
            } else {
                stored
            };
            chosen.trim().to_string()
        }
        Provider::Gemini => "https://aistudio.google.com/app/apikey".to_string(),
        Provider::Anthropic => "https://console.anthropic.com/settings/keys".to_string(),
    }
}

/// Python's `is_valid_key_page_url`: https to any host counts, http only to
/// a local test target (`localhost`, `127.0.0.1`, `::1`).
pub fn is_valid_key_page_url(url: &str) -> bool {
    let url = url.trim();
    let host = match url_hostname(url) {
        Some(host) => host,
        None => return false,
    };
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("https://") {
        true
    } else if lower.starts_with("http://") {
        matches!(host.as_str(), "localhost" | "127.0.0.1" | "::1")
    } else {
        false
    }
}

// --------------------------------------------------------------------------
// Small helpers used above
// --------------------------------------------------------------------------

impl Profiles {
    /// Mutable iteration over the three engine slots.
    fn iter_mut_name(&mut self) -> impl Iterator<Item = (Provider, &mut Profile)> {
        [Provider::Gemini, Provider::OpenAi, Provider::Anthropic]
            .into_iter()
            .zip([&mut self.gemini, &mut self.openai, &mut self.anthropic])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_cfg() -> (Paths, Config) {
        let paths = Paths::temp();
        (paths.clone(), Config::default())
    }

    #[test]
    fn defaults_match_python() {
        let c = Config::default();
        assert_eq!(c.provider, Provider::Gemini);
        assert_eq!(c.model, GEMINI_DEFAULT_MODEL);
        assert_eq!(c.direction, "en2fa");
        assert_eq!(c.ui_lang, Lang::Fa);
        assert_eq!(c.theme, Theme::System);
        assert_eq!(c.temperature, 0.1);
        assert_eq!(c.chunk_max_chars, 6000);
        assert_eq!(c.context_tail_chars, 1200);
        assert_eq!(c.quality_mode, "max");
        assert!(c.gemini_fallback);
        assert!(c.structure_auto && c.structure_ai && c.structure_editor);
        assert_eq!(c.base_url, OPENAI_LOOPBACK_BASE_URL);
        assert_eq!(c.anthropic_base_mode, "default");
    }

    #[test]
    fn legacy_gemini_model_detection() {
        assert!(is_legacy_gemini_model(None));
        assert!(is_legacy_gemini_model(Some("")));
        assert!(is_legacy_gemini_model(Some("gemini-3.6-flash")));
        assert!(is_legacy_gemini_model(Some("models/GEMINI-3.8-FLASH")));
        assert!(!is_legacy_gemini_model(Some("gemini-4-hydrogen")));
        assert!(!is_legacy_gemini_model(Some("my-custom-model")));
    }

    #[test]
    fn url_hostname_parsing() {
        assert_eq!(
            url_hostname("http://localhost:11434/v1").as_deref(),
            Some("localhost")
        );
        assert_eq!(
            url_hostname("https://api.example.com").as_deref(),
            Some("api.example.com")
        );
        assert_eq!(
            url_hostname("https://API.Example.com/x").as_deref(),
            Some("api.example.com")
        );
        assert_eq!(url_hostname("http://[::1]:8080").as_deref(), Some("::1"));
        assert_eq!(url_hostname("user:pass@host:1/v1").as_deref(), Some("host"));
        assert_eq!(url_hostname(""), None);
    }

    #[test]
    fn save_load_roundtrip_keeps_secrets() {
        let (paths, mut cfg) = temp_cfg();
        cfg.api_key = "sk-test-key".to_string();
        cfg.gemini_proxy = "http://proxy:3128".to_string();
        cfg.provider = Provider::OpenAi;
        cfg.base_url = "https://openai.example.com/v1".to_string();
        cfg.model = "gpt-test".to_string();
        cfg.save_at(&paths).unwrap();

        let loaded = Config::load_at(&paths);
        assert_eq!(loaded.api_key, "sk-test-key");
        assert_eq!(loaded.gemini_proxy, "http://proxy:3128");
        assert_eq!(loaded.provider, Provider::OpenAi);
        assert_eq!(loaded.base_url, "https://openai.example.com/v1");
        assert_eq!(loaded.model, "gpt-test");
        // The key must be stored encrypted, not in the clear.
        let raw = std::fs::read_to_string(paths.config_file()).unwrap();
        assert!(raw.contains("dpapi:") || raw.contains("b64:"), "{raw}");
        assert!(!raw.contains("sk-test-key"), "{raw}");
    }

    #[test]
    fn corrupt_config_is_set_aside_and_yields_defaults() {
        let paths = Paths::temp();
        std::fs::create_dir_all(paths.config_dir()).unwrap();
        std::fs::write(paths.config_file(), "{not json").unwrap();
        let cfg = Config::load_at(&paths);
        assert_eq!(cfg.model, GEMINI_DEFAULT_MODEL);
        assert!(
            paths
                .config_file()
                .with_extension("json.corrupt.bak")
                .exists()
                || corrupt_backup_path(&paths.config_file()).exists()
        );
    }

    #[test]
    fn switch_provider_does_not_leak() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Gemini;
        cfg.api_key = "gemini-key".to_string();
        cfg.model = "gemini-4-hydrogen".to_string();
        cfg.gemini_proxy = "http://proxy:3128".to_string();

        switch_provider(&mut cfg, Provider::OpenAi);
        assert_eq!(cfg.api_key, "");
        assert_eq!(cfg.base_url, OPENAI_LOOPBACK_BASE_URL);
        assert_eq!(cfg.model, "");

        cfg.api_key = "openai-key".to_string();
        cfg.model = "gpt-test".to_string();

        switch_provider(&mut cfg, Provider::Gemini);
        assert_eq!(cfg.api_key, "gemini-key");
        assert_eq!(cfg.model, "gemini-4-hydrogen");
        assert_eq!(cfg.gemini_proxy, "http://proxy:3128");

        switch_provider(&mut cfg, Provider::OpenAi);
        assert_eq!(cfg.api_key, "openai-key");
        assert_eq!(cfg.model, "gpt-test");
    }

    #[test]
    fn reset_settings_preserves_access_but_not_models() {
        // A config that has been through `ensure_profiles`: the flat values
        // are the active engine's profile. Reset must preserve that access
        // while every model returns to its engine default.
        let stored = Profiles {
            anthropic: Profile {
                api_key: "sk-ant-key".to_string(),
                base_url: Some("https://gateway.example.com".to_string()),
                base_mode: Some("custom".to_string()),
                key_url: Some("https://example.com/key".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut cfg = Config::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant-key".to_string();
        cfg.base_url = "https://gateway.example.com".to_string();
        cfg.anthropic_base_mode = "custom".to_string();
        cfg.model = "claude-sonnet-5".to_string();
        cfg.key_url = "https://example.com/key".to_string();
        cfg.ui_lang = Lang::En;
        cfg.theme = Theme::Dark;
        ensure_profiles(&mut cfg, Some(&stored));

        let fresh = reset_settings(&cfg);
        assert_eq!(fresh.provider, Provider::Gemini);
        assert_eq!(fresh.model, GEMINI_DEFAULT_MODEL);
        assert_eq!(fresh.ui_lang, Lang::Fa);
        assert_eq!(fresh.theme, Theme::System);
        // Anthropic access survives on its own profile.
        assert_eq!(fresh.profiles.anthropic.api_key, "sk-ant-key");
        assert_eq!(
            fresh.profiles.anthropic.base_url.as_deref(),
            Some("https://gateway.example.com")
        );
        assert_eq!(
            fresh.profiles.anthropic.base_mode.as_deref(),
            Some("custom")
        );
        assert_eq!(
            fresh.profiles.anthropic.key_url.as_deref(),
            Some("https://example.com/key")
        );
        // Models go back to their engine defaults, and the anthropic model
        // with them.
        assert_eq!(fresh.model, GEMINI_DEFAULT_MODEL);
        assert_eq!(
            fresh.profiles.anthropic.model.as_deref(),
            Some(ANTHROPIC_DEFAULT_MODEL)
        );
        assert_eq!(
            fresh.profiles.gemini.model.as_deref(),
            Some(GEMINI_DEFAULT_MODEL)
        );
        // And Gemini is the active engine.
        assert_eq!(fresh.provider, Provider::Gemini);
    }

    #[test]
    fn reset_settings_preserves_a_legacy_flat_config() {
        // Pre-profiles shape: nothing stored under `profiles` at all, so the
        // flat values are the only record of the user's access.
        let mut cfg = Config::default();
        cfg.profiles = Profiles::default();
        cfg.profiles.anthropic = Profile::default();
        cfg.provider = Provider::Anthropic;
        cfg.api_key = "sk-ant-key".to_string();
        cfg.base_url = "https://gateway.example.com".to_string();

        let fresh = reset_settings(&cfg);
        assert_eq!(fresh.profiles.anthropic.api_key, "sk-ant-key");
        assert_eq!(
            fresh.profiles.anthropic.base_url.as_deref(),
            Some("https://gateway.example.com")
        );
        // Gemini stays the active engine.
        assert_eq!(fresh.provider, Provider::Gemini);
    }

    #[test]
    fn validate_config_messages() {
        let mut cfg = Config::default();
        cfg.provider = Provider::OpenAi;
        cfg.base_url = "  ".to_string();
        assert!(validate_config(&cfg).is_some());

        cfg.provider = Provider::Gemini;
        cfg.api_key = "".to_string();
        assert!(validate_config(&cfg).is_some());
        cfg.api_key = "k".to_string();
        cfg.gemini_proxy = "not-a-url".to_string();
        assert!(validate_config(&cfg).is_some());
        cfg.gemini_proxy = "http://proxy:3128".to_string();
        assert!(validate_config(&cfg).is_none());

        cfg.provider = Provider::Anthropic;
        cfg.api_key = "".to_string();
        assert!(validate_config(&cfg).is_some());
        cfg.api_key = "k".to_string();
        cfg.anthropic_base_mode = "default".to_string();
        assert!(validate_config(&cfg).is_none());
        cfg.anthropic_base_mode = "custom".to_string();
        cfg.base_url = "".to_string();
        assert!(validate_config(&cfg).is_some());
        cfg.base_url = "https://gw.example.com".to_string();
        assert!(validate_config(&cfg).is_none());
    }

    #[test]
    fn loopback_gemini_endpoint_is_cleared_on_migration() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Gemini;
        cfg.base_url = "http://localhost:11434/v1".to_string();
        cfg.gemini_endpoint_version = 0;
        ensure_profiles(&mut cfg, None);
        assert_eq!(cfg.base_url, "");
        assert_eq!(cfg.gemini_endpoint_version, 1);
        assert_eq!(cfg.profiles.gemini.base_url.as_deref(), Some(""));
    }

    #[test]
    fn legacy_gemini_model_is_upgraded_on_load() {
        let paths = Paths::temp();
        std::fs::create_dir_all(paths.config_dir()).unwrap();
        std::fs::write(
            paths.config_file(),
            r#"{"provider":"gemini","model":"gemini-3.6-flash","gemini_endpoint_version":1}"#,
        )
        .unwrap();
        let cfg = Config::load_at(&paths);
        assert_eq!(cfg.model, GEMINI_DEFAULT_MODEL);
        assert_eq!(
            cfg.profiles.gemini.model.as_deref(),
            Some(GEMINI_DEFAULT_MODEL)
        );
    }

    #[test]
    fn save_preserves_other_engine_profiles() {
        let (paths, mut cfg) = temp_cfg();
        cfg.provider = Provider::Gemini;
        cfg.api_key = "gemini-key".to_string();
        // Give openai a stored profile, then save a gemini-shaped config.
        cfg.profiles.openai.api_key = "openai-key".to_string();
        cfg.profiles.openai.model = Some("gpt-stored".to_string());
        cfg.save_at(&paths).unwrap();

        let loaded = Config::load_at(&paths);
        assert_eq!(loaded.profiles.openai.api_key, "openai-key");
        assert_eq!(loaded.profiles.openai.model.as_deref(), Some("gpt-stored"));
    }

    #[test]
    fn paths_are_isolated_under_test_mode() {
        assert!(test_mode());
        let base = config_base();
        assert!(
            base.starts_with(std::env::temp_dir()) || base.ends_with(".config"),
            "{base:?}"
        );
    }

    #[test]
    fn anthropic_price_lookup() {
        assert_eq!(anthropic_prices("claude-sonnet-5-5"), Some((2.0, 10.0)));
        assert_eq!(anthropic_prices("claude-opus-4"), Some((15.0, 75.0)));
        assert_eq!(anthropic_prices("claude-unknown"), None);
    }

    #[test]
    fn key_page_url_follows_provider() {
        let mut cfg = Config::default();
        cfg.provider = Provider::Gemini;
        assert_eq!(
            key_page_url_for(&cfg),
            "https://aistudio.google.com/app/apikey"
        );
        cfg.provider = Provider::Anthropic;
        assert_eq!(
            key_page_url_for(&cfg),
            "https://console.anthropic.com/settings/keys"
        );
        // OpenAI: an empty profile field falls back to the flat field.
        cfg.provider = Provider::OpenAi;
        cfg.key_url = "https://flat.example.com/keys".to_string();
        assert_eq!(key_page_url_for(&cfg), "https://flat.example.com/keys");
        // A non-empty profile field wins and is trimmed.
        cfg.profiles.openai.key_url = Some("  https://prof.example.com/keys ".to_string());
        assert_eq!(key_page_url_for(&cfg), "https://prof.example.com/keys");
        // A whitespace-only field is non-empty (Python truthiness) but
        // trims to "".
        cfg.profiles.openai.key_url = Some("   ".to_string());
        assert_eq!(key_page_url_for(&cfg), "");
    }

    #[test]
    fn key_page_url_validation() {
        assert!(is_valid_key_page_url("https://example.com/keys"));
        assert!(!is_valid_key_page_url("http://example.com/keys"));
        assert!(!is_valid_key_page_url("example.com/keys"));
        assert!(!is_valid_key_page_url(""));
        assert!(is_valid_key_page_url("http://127.0.0.1:8899/"));
        assert!(is_valid_key_page_url("http://localhost:8899/"));
        assert!(is_valid_key_page_url("http://[::1]:8899/keys"));
        assert!(!is_valid_key_page_url("https://"));
        assert!(is_valid_key_page_url("  https://example.com/keys  "));
    }
}
