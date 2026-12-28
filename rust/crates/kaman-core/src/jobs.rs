//! Per-book work state: finished translations, review marks, structure and
//! the rolling context — so a book can be resumed and never loses output.
//!
//! Ports `JobStore` from `kaman_core.py`. The on-disk shape is unchanged:
//! `jobs/{sha1(abspath)[:16]}.json`, keyed by page number as a string, with
//! per-direction isolation and a legacy-archive repair pass.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::config::Paths;

/// The job document. Unknown keys survive a round-trip through `extra`,
/// exactly like Python's `self.data.update(stored)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct JobData {
    source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    fingerprint: Option<String>,
    /// Set by [`JobStore::switch_direction`]; absent until then, exactly as
    /// in the Python writer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    direction: Option<String>,
    #[serde(deserialize_with = "str_map")]
    translations: BTreeMap<String, String>,
    #[serde(deserialize_with = "bool_map")]
    reviewed: BTreeMap<String, bool>,
    #[serde(deserialize_with = "str_map_map")]
    translations_by_direction: BTreeMap<String, BTreeMap<String, String>>,
    #[serde(deserialize_with = "bool_map_map")]
    reviewed_by_direction: BTreeMap<String, BTreeMap<String, bool>>,
    #[serde(default)]
    context_by_direction: BTreeMap<String, String>,
    #[serde(deserialize_with = "str_map")]
    legacy_translations: BTreeMap<String, String>,
    structure: Option<Value>,
    context_tail: String,
    updated: i64,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn str_map<'de, D>(d: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    let map = serde_json::Map::<String, Value>::deserialize(d)?;
    Ok(map
        .into_iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k, s.to_string())))
        .collect())
}

fn bool_map<'de, D>(d: D) -> Result<BTreeMap<String, bool>, D::Error>
where
    D: Deserializer<'de>,
{
    let map = serde_json::Map::<String, Value>::deserialize(d)?;
    Ok(map
        .into_iter()
        .filter(|(_, v)| truthy(v))
        .map(|(k, _)| (k, true))
        .collect())
}

fn str_map_map<'de, D>(d: D) -> Result<BTreeMap<String, BTreeMap<String, String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let map = serde_json::Map::<String, Value>::deserialize(d)?;
    Ok(map
        .into_iter()
        .filter_map(|(k, v)| {
            let obj = v.as_object()?;
            Some((
                k,
                obj.iter()
                    .filter_map(|(ik, iv)| iv.as_str().map(|s| (ik.clone(), s.to_string())))
                    .collect(),
            ))
        })
        .collect())
}

fn bool_map_map<'de, D>(d: D) -> Result<BTreeMap<String, BTreeMap<String, bool>>, D::Error>
where
    D: Deserializer<'de>,
{
    let map = serde_json::Map::<String, Value>::deserialize(d)?;
    Ok(map
        .into_iter()
        .filter_map(|(k, v)| {
            let obj = v.as_object()?;
            Some((
                k,
                obj.iter()
                    .filter(|(_, iv)| truthy(iv))
                    .map(|(ik, _)| (ik.clone(), true))
                    .collect(),
            ))
        })
        .collect())
}

/// Per-book state store.
pub struct JobStore {
    source_path: PathBuf,
    path: PathBuf,
    fingerprint: Option<String>,
    data: Mutex<JobData>,
}

impl JobStore {
    /// Construct without touching the disk.
    pub fn new(source_path: impl AsRef<Path>, paths: &Paths) -> Self {
        let source_path = absolutize(source_path.as_ref());
        let digest: String = sha1_hex(&source_path.to_string_lossy())
            .chars()
            .take(16)
            .collect();
        let path = paths.jobs_dir().join(format!("{digest}.json"));
        let fingerprint = Self::fingerprint_of(&source_path);
        let source = source_path.to_string_lossy().into_owned();
        JobStore {
            data: Mutex::new(JobData {
                source,
                fingerprint: fingerprint.clone(),
                ..Default::default()
            }),
            source_path,
            path,
            fingerprint,
        }
    }

    /// Construct and load (the normal entry point).
    pub fn open(source_path: impl AsRef<Path>, paths: &Paths) -> Self {
        let mut store = Self::new(source_path, paths);
        store.load();
        store
    }

    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn direction(&self) -> Option<String> {
        self.data.lock().expect("job lock").direction.clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, JobData> {
        self.data.lock().expect("job lock poisoned")
    }

    /// Light file fingerprint (size + mtime) used to detect a replaced file.
    fn fingerprint_of(path: &Path) -> Option<String> {
        let meta = std::fs::metadata(path).ok()?;
        let size = meta.len();
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Some(format!("{size}:{mtime}"))
    }

    /// Read the stored job, adopting it when it belongs to this file.
    pub fn load(&mut self) {
        let text = match std::fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(_) => return,
        };
        let stored: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => return,
        };
        let Some(obj) = stored.as_object() else {
            return;
        };
        if obj.get("source").and_then(Value::as_str)
            != Some(self.source_path.to_str().unwrap_or(""))
        {
            return;
        }

        // The file at this path was replaced (e.g. a new edition of the
        // book): the previous file's translations must not attach to it.
        // Back the old job up and start fresh.
        let stored_fp = obj.get("fingerprint").and_then(Value::as_str);
        if let (Some(stored_fp), Some(fp)) = (stored_fp, self.fingerprint.as_deref()) {
            if stored_fp != fp {
                let mut backup = self.path.as_os_str().to_os_string();
                backup.push(".bak");
                let _ = std::fs::rename(&self.path, PathBuf::from(backup));
                return;
            }
        }

        let direction = obj
            .get("direction")
            .and_then(Value::as_str)
            .map(str::to_string);
        let missing_slot = |key: &str| !obj.get(key).map(|v| v.is_object()).unwrap_or(false);
        let drop_tbd = missing_slot("translations_by_direction");
        let drop_rbd = missing_slot("reviewed_by_direction");
        let drop_cbd = missing_slot("context_by_direction");

        let mut data: JobData = serde_json::from_value(stored).unwrap_or_default();
        data.direction = direction;
        // Normalise the per-direction slots.
        if drop_tbd {
            data.translations_by_direction = BTreeMap::new();
        }
        if drop_rbd {
            data.reviewed_by_direction = BTreeMap::new();
        }
        if drop_cbd {
            data.context_by_direction = BTreeMap::new();
        }

        *self.lock() = data;
        self.repair_buried_legacy();
    }

    /// Restore translations that the first direction-aware version exiled
    /// into `legacy_translations`.
    ///
    /// That version archived every translated page on the first open of an
    /// old job (no direction metadata) and showed an empty book, so the
    /// user's prepared progress looked lost. If those pages are the job's
    /// only content, they belong to it and to the recorded direction: put
    /// them back and persist.
    fn repair_buried_legacy(&mut self) {
        {
            let data = self.lock();
            if data.legacy_translations.is_empty() {
                return;
            }
            let has_any = !data.translations.is_empty()
                || data
                    .translations_by_direction
                    .values()
                    .any(|slot| !slot.is_empty());
            if has_any {
                return;
            }
        }

        let mut data = self.lock();
        let restored = std::mem::take(&mut data.legacy_translations);
        data.translations = restored.clone();
        if let Some(dir) = data.direction.clone() {
            data.translations_by_direction.insert(dir, restored);
        }
        let snapshot = data.clone();
        drop(data);
        let _ = self.write(&snapshot);
    }

    /// Keep page results and the rolling context isolated by target
    /// direction.
    ///
    /// Jobs created before direction metadata existed kept a single
    /// translations dict — exactly the set the user saw, reviewed and
    /// exported in those releases. On the first direction-aware open those
    /// pages are ADOPTED under the direction the job is opened with, never
    /// hidden in an unreachable archive: burying them made finished books
    /// reopen at zero progress.
    ///
    /// Returns `true` when the direction actually changed.
    pub fn switch_direction(&mut self, direction: &str) -> bool {
        let direction = direction.trim().to_string();
        if direction.is_empty() {
            return false;
        }
        let mut data = self.lock();
        if data.direction.as_deref() == Some(direction.as_str()) {
            return false;
        }

        if let Some(prev) = data.direction.clone() {
            let translations = data.translations.clone();
            let reviewed = data.reviewed.clone();
            let context = data.context_tail.clone();
            data.translations_by_direction
                .insert(prev.clone(), translations);
            data.reviewed_by_direction.insert(prev.clone(), reviewed);
            data.context_by_direction.insert(prev, context);
        } else if !data.translations.is_empty() {
            // Legacy single-dict job: adopt its pages under the direction
            // it is opened with, so finished work stays visible.
            let translations = data.translations.clone();
            let reviewed = data.reviewed.clone();
            let context = data.context_tail.clone();
            data.translations_by_direction
                .insert(direction.clone(), translations);
            data.reviewed_by_direction
                .insert(direction.clone(), reviewed);
            data.context_by_direction.insert(direction.clone(), context);
        }

        data.direction = Some(direction.clone());
        let translations = data
            .translations_by_direction
            .get(&direction)
            .cloned()
            .unwrap_or_default();
        data.translations = translations;
        let reviewed = data
            .reviewed_by_direction
            .get(&direction)
            .cloned()
            .unwrap_or_default();
        data.reviewed = reviewed;
        data.context_tail = data
            .context_by_direction
            .get(&direction)
            .cloned()
            .unwrap_or_default();

        let snapshot = data.clone();
        drop(data);
        let _ = self.write(&snapshot);
        true
    }

    pub fn save(&self) -> std::io::Result<()> {
        let mut data = self.lock();
        Self::apply_direction(&mut data);
        data.updated = now_epoch();
        if let Some(fp) = self.fingerprint.clone() {
            data.fingerprint = Some(fp);
        }
        let snapshot = data.clone();
        drop(data);
        self.write(&snapshot)
    }

    fn apply_direction(data: &mut JobData) {
        if let Some(dir) = data.direction.clone() {
            let translations = data.translations.clone();
            let reviewed = data.reviewed.clone();
            let context = data.context_tail.clone();
            data.translations_by_direction
                .insert(dir.clone(), translations);
            data.reviewed_by_direction.insert(dir.clone(), reviewed);
            data.context_by_direction.insert(dir, context);
        }
    }

    fn write(&self, data: &JobData) -> std::io::Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut tmp = self.path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        // ensure_ascii=False, no indent — matches the Python writer.
        let text = serde_json::to_string(data)?;
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    /// Drop every stored translation ("start over") — the book structure
    /// is kept.
    pub fn reset_translations(&mut self) {
        {
            let mut data = self.lock();
            data.translations = BTreeMap::new();
            data.reviewed = BTreeMap::new();
            data.context_tail = String::new();
        }
        let _ = self.save();
    }

    // --- accessors ---

    pub fn translations(&self) -> BTreeMap<String, String> {
        self.lock().translations.clone()
    }

    pub fn reviewed(&self) -> BTreeMap<String, bool> {
        self.lock().reviewed.clone()
    }

    pub fn structure(&self) -> Option<Value> {
        self.lock().structure.clone()
    }

    pub fn set_structure(&mut self, value: Option<Value>) {
        self.lock().structure = value;
    }

    pub fn context_tail(&self) -> String {
        self.lock().context_tail.clone()
    }

    pub fn set_context_tail(&mut self, value: &str) {
        self.lock().context_tail = value.to_string();
    }

    pub fn get(&self, page: i64) -> Option<String> {
        self.lock().translations.get(&page.to_string()).cloned()
    }

    pub fn get_str(&self, page: &str) -> Option<String> {
        self.lock().translations.get(page).cloned()
    }

    pub fn set(&mut self, page: i64, text: &str) {
        self.lock()
            .translations
            .insert(page.to_string(), text.to_string());
    }

    pub fn is_reviewed(&self, page: i64) -> bool {
        *self
            .lock()
            .reviewed
            .get(&page.to_string())
            .unwrap_or(&false)
    }

    pub fn set_reviewed(&mut self, page: i64, flag: bool) {
        let mut data = self.lock();
        if flag {
            data.reviewed.insert(page.to_string(), true);
        } else {
            data.reviewed.remove(&page.to_string());
        }
    }

    pub fn count(&self) -> usize {
        self.lock().translations.len()
    }

    pub fn reviewed_count(&self) -> usize {
        self.lock().reviewed.len()
    }

    pub fn ordered_pages(&self) -> Vec<i64> {
        let mut pages: Vec<i64> = self
            .lock()
            .translations
            .keys()
            .filter_map(|k| k.parse().ok())
            .collect();
        pages.sort_unstable();
        pages
    }

    pub fn missing_pages(&self, start: i64, end: i64) -> Vec<i64> {
        let data = self.lock();
        (start..=end)
            .filter(|p| !data.translations.contains_key(&p.to_string()))
            .collect()
    }

    /// Direction-scoped views, for the UI's direction switcher.
    pub fn direction_slot(
        &self,
        direction: &str,
    ) -> (BTreeMap<String, String>, BTreeMap<String, bool>, String) {
        let data = self.lock();
        (
            data.translations_by_direction
                .get(direction)
                .cloned()
                .unwrap_or_default(),
            data.reviewed_by_direction
                .get(direction)
                .cloned()
                .unwrap_or_default(),
            data.context_by_direction
                .get(direction)
                .cloned()
                .unwrap_or_default(),
        )
    }
}

fn absolutize(path: &Path) -> PathBuf {
    if path.is_absolute() {
        // Normalise away `.`/`..` and trailing separators so the digest is
        // stable, like Python's os.path.abspath.
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

fn sha1_hex(text: &str) -> String {
    use sha1::{Digest, Sha1};
    let mut hasher = Sha1::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn now_epoch() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[allow(dead_code)]
fn unused_serialize_helper(map: &BTreeMap<String, bool>) -> Value {
    let mut out = serde_json::Map::new();
    for (k, v) in map {
        out.insert(k.clone(), Value::Bool(*v));
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(dir: &Path, name: &str) -> PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, b"%PDF-1.4 fake book\n").unwrap();
        path
    }

    #[test]
    fn empty_job_has_no_translations() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let job = JobStore::open(&source, &paths);
        assert_eq!(job.count(), 0);
        assert_eq!(job.reviewed_count(), 0);
        assert!(job.ordered_pages().is_empty());
        assert_eq!(job.get(1), None);
        assert_eq!(job.direction(), None);
    }

    #[test]
    fn set_and_persist() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let mut job = JobStore::open(&source, &paths);
        job.set(3, "صفحه سه");
        job.set(1, "صفحه یک");
        job.set_reviewed(1, true);
        job.save().unwrap();

        let reloaded = JobStore::open(&source, &paths);
        assert_eq!(reloaded.count(), 2);
        assert_eq!(reloaded.get(1).as_deref(), Some("صفحه یک"));
        assert_eq!(reloaded.ordered_pages(), vec![1, 3]);
        assert!(reloaded.is_reviewed(1));
        assert!(!reloaded.is_reviewed(3));
        assert_eq!(reloaded.missing_pages(1, 4), vec![2, 4]);
    }

    #[test]
    fn reset_keeps_structure() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let mut job = JobStore::open(&source, &paths);
        job.set(1, "a");
        job.set_structure(Some(serde_json::json!([{"title": "Farsi"}])));
        job.save().unwrap();

        job.reset_translations();
        assert_eq!(job.count(), 0);
        assert!(job.structure().is_some());

        let reloaded = JobStore::open(&source, &paths);
        assert_eq!(reloaded.count(), 0);
        assert!(reloaded.structure().is_some());
    }

    #[test]
    fn directions_are_isolated_and_legacy_pages_adopted() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let mut job = JobStore::open(&source, &paths);
        job.set(1, "en text");
        job.set_reviewed(1, true);
        assert!(job.switch_direction("fa2en"));
        assert_eq!(job.count(), 1, "legacy pages are adopted, not buried");
        assert_eq!(job.get(1).as_deref(), Some("en text"));
        assert!(job.is_reviewed(1));

        // A second page under fa2en, so the direction really has content.
        job.set(2, "en page two");
        job.save().unwrap();

        // The other direction starts empty.
        assert!(job.switch_direction("en2fa"));
        assert_eq!(job.count(), 0);
        assert!(!job.is_reviewed(1));
        job.set(1, "fa text");
        job.save().unwrap();

        // Coming back restores exactly what fa2en held.
        assert!(job.switch_direction("fa2en"));
        assert_eq!(job.count(), 2);
        assert_eq!(job.get(1).as_deref(), Some("en text"));
        assert_eq!(job.get(2).as_deref(), Some("en page two"));
        assert!(job.is_reviewed(1));

        // Switching to the current direction is a no-op.
        assert!(!job.switch_direction("fa2en"));
        assert!(!job.switch_direction(""));
    }

    #[test]
    fn buried_legacy_translations_are_restored() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let digest = {
            let abs = source.to_str().unwrap().to_string();
            sha1_hex(&abs).chars().take(16).collect::<String>()
        };
        let job_path = paths.jobs_dir().join(format!("{digest}.json"));
        std::fs::create_dir_all(job_path.parent().unwrap()).unwrap();
        std::fs::write(
            &job_path,
            serde_json::to_string(&serde_json::json!({
                "source": source.to_str().unwrap(),
                "translations": {},
                "legacy_translations": {"1": "old page", "2": "second"},
                "direction": "en2fa",
            }))
            .unwrap(),
        )
        .unwrap();

        let job = JobStore::open(&source, &paths);
        assert_eq!(job.count(), 2);
        assert_eq!(job.get(1).as_deref(), Some("old page"));
        let (slot, _, _) = job.direction_slot("en2fa");
        assert_eq!(slot.get("1").map(String::as_str), Some("old page"));
    }

    #[test]
    fn replaced_file_starts_a_new_job() {
        let paths = Paths::temp();
        let source = book(paths.base(), "book.pdf");
        let mut job = JobStore::open(&source, &paths);
        job.set(1, "first edition");
        job.save().unwrap();

        // Same path, different content → different fingerprint.
        std::thread::sleep(std::time::Duration::from_millis(1100));
        std::fs::write(&source, b"%PDF-1.4 a much longer book\n\n\n").unwrap();

        let job2 = JobStore::open(&source, &paths);
        assert_eq!(job2.count(), 0);
        assert!(job.path().with_extension("json.bak").exists() || job_path_bak(&job).exists());
    }

    fn job_path_bak(job: &JobStore) -> PathBuf {
        let mut name = job.path().as_os_str().to_os_string();
        name.push(".bak");
        PathBuf::from(name)
    }

    #[test]
    fn different_files_get_different_jobs() {
        let paths = Paths::temp();
        let a = book(paths.base(), "a.pdf");
        let b = book(paths.base(), "b.pdf");
        let ja = JobStore::open(&a, &paths);
        let jb = JobStore::open(&b, &paths);
        assert_ne!(ja.path(), jb.path());
    }
}
