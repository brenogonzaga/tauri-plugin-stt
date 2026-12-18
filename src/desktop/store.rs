use std::fs;
use std::path::{Path, PathBuf};

use super::catalogue::{ModelSpec, CATALOGUE};
use crate::error::{Error, Result};
use crate::models::{WhisperModelInfo, WhisperModelsResponse};

/// Remembers the selected model across launches.
const ACTIVE_MARKER: &str = "active.txt";

/// The models on disk, and which of them is selected.
pub struct ModelStore {
    dir: PathBuf,
}

impl ModelStore {
    pub fn new(dir: PathBuf) -> Self {
        let store = Self { dir };
        store.sweep_partial_downloads();
        store
    }

    pub fn path(&self, spec: &ModelSpec) -> PathBuf {
        self.dir.join(spec.file_name())
    }

    /// Where a download lives until it is complete and verified.
    pub fn partial_path(&self, spec: &ModelSpec) -> PathBuf {
        self.path(spec).with_extension("part")
    }

    pub fn is_installed(&self, spec: &ModelSpec) -> bool {
        self.path(spec).is_file()
    }

    /// The selected model, or the best guess among the installed ones when
    /// nothing was selected or the selection is gone.
    pub fn active(&self) -> Option<&'static ModelSpec> {
        let marker = fs::read_to_string(self.marker_path()).unwrap_or_default();
        CATALOGUE
            .iter()
            .filter(|spec| self.is_installed(spec))
            .min_by_key(|spec| (spec.id != marker.trim(), !spec.is_recommended()))
    }

    pub fn set_active(&self, spec: &ModelSpec) -> Result<()> {
        if !self.is_installed(spec) {
            return Err(Error::ModelNotInstalled(spec.id.into()));
        }
        Ok(fs::write(self.marker_path(), spec.id)?)
    }

    /// Moves a finished download into place. The first model installed
    /// becomes active; later ones never take over from it.
    pub fn add(&self, spec: &'static ModelSpec, partial: &Path) -> Result<()> {
        let active = self.active().unwrap_or(spec);
        fs::rename(partial, self.path(spec))?;
        self.set_active(active)
    }

    /// Deletes a model. Removing one that is not installed is not an error.
    pub fn remove(&self, spec: &ModelSpec) -> Result<()> {
        if self.is_installed(spec) {
            fs::remove_file(self.path(spec))?;
        }
        Ok(())
    }

    /// Already installed models are always listed, so one that is advanced
    /// or too big for this machine can still be seen and removed.
    pub fn list(&self, include_advanced: bool, host_mb: u32) -> WhisperModelsResponse {
        let active = self.active().map(|spec| spec.id);
        let models = CATALOGUE
            .iter()
            .map(|spec| WhisperModelInfo {
                id: spec.id.into(),
                display_name: spec.display_name.into(),
                size_mb: spec.size_mb,
                required_memory_mb: spec.required_memory_mb,
                installed: self.is_installed(spec),
                active: active == Some(spec.id),
                recommended: spec.is_recommended(),
                tier: spec.tier.into(),
                language: spec.is_english_only().then(|| "en".into()),
                fits_in_memory: spec.fits(host_mb),
                advanced: spec.is_advanced(),
            })
            .filter(|model| {
                model.installed || include_advanced || (!model.advanced && model.fits_in_memory)
            })
            .collect();

        WhisperModelsResponse {
            models,
            active: active.map(Into::into),
            total_disk_bytes: CATALOGUE
                .iter()
                .filter_map(|spec| fs::metadata(self.path(spec)).ok())
                .map(|meta| meta.len())
                .sum(),
            system_memory_mb: host_mb,
        }
    }

    fn marker_path(&self) -> PathBuf {
        self.dir.join(ACTIVE_MARKER)
    }

    /// A download killed mid-flight leaves a file no command can see.
    fn sweep_partial_downloads(&self) {
        for spec in CATALOGUE {
            let _ = fs::remove_file(self.partial_path(spec));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::catalogue::find;
    use super::super::test_dir::TestDir;
    use super::*;

    const HOST_MB: u32 = 8 * 1024;

    fn store(dir: &TestDir) -> ModelStore {
        ModelStore::new(dir.path().to_path_buf())
    }

    fn install(store: &ModelStore, id: &str) -> &'static ModelSpec {
        let spec = find(id).unwrap();
        let partial = store.partial_path(spec);
        fs::write(&partial, b"ggml").unwrap();
        store.add(spec, &partial).unwrap();
        spec
    }

    fn active(store: &ModelStore) -> Option<&'static str> {
        store.active().map(|spec| spec.id)
    }

    #[test]
    fn the_first_model_installed_stays_active() {
        let dir = TestDir::new();
        let store = store(&dir);
        assert_eq!(active(&store), None);

        install(&store, "small");
        // Both a smaller model and the recommended one come later.
        install(&store, "tiny");
        install(&store, "base");
        assert_eq!(active(&store), Some("small"));
    }

    #[test]
    fn the_selection_outlives_the_store() {
        let dir = TestDir::new();
        install(&store(&dir), "tiny");
        let base = install(&store(&dir), "base");
        store(&dir).set_active(base).unwrap();
        assert_eq!(active(&store(&dir)), Some("base"));
    }

    #[test]
    fn without_a_selection_the_recommended_model_wins() {
        let dir = TestDir::new();
        for id in ["tiny", "base", "small"] {
            fs::write(store(&dir).path(find(id).unwrap()), b"ggml").unwrap();
        }
        assert_eq!(active(&store(&dir)), Some("base"));
    }

    #[test]
    fn removing_the_active_model_falls_back_to_another() {
        let dir = TestDir::new();
        let store = store(&dir);
        let tiny = install(&store, "tiny");
        install(&store, "small");

        store.remove(tiny).unwrap();
        assert_eq!(active(&store), Some("small"));
        // Idempotent.
        store.remove(tiny).unwrap();
    }

    #[test]
    fn only_an_installed_model_can_be_selected() {
        let dir = TestDir::new();
        assert!(matches!(
            store(&dir).set_active(find("tiny").unwrap()),
            Err(Error::ModelNotInstalled(_))
        ));
    }

    #[test]
    fn lists_what_the_machine_can_run_plus_what_it_has() {
        let dir = TestDir::new();
        let store = store(&dir);
        let ids = |include_advanced, host_mb| -> Vec<String> {
            let models = store.list(include_advanced, host_mb).models;
            models.into_iter().map(|model| model.id).collect()
        };

        assert!(!ids(false, HOST_MB).contains(&"large-v3".to_string()));
        assert_eq!(ids(true, HOST_MB).len(), CATALOGUE.len());
        assert!(!ids(false, 2048).contains(&"medium".to_string()));

        install(&store, "large-v3");
        assert!(ids(false, 2048).contains(&"large-v3".to_string()));
        assert_eq!(store.list(false, HOST_MB).total_disk_bytes, 4);
    }

    #[test]
    fn leftovers_of_a_killed_download_are_swept_at_startup() {
        let dir = TestDir::new();
        let partial = store(&dir).partial_path(find("tiny").unwrap());
        fs::write(&partial, b"half").unwrap();
        store(&dir);
        assert!(!partial.exists());
    }
}
