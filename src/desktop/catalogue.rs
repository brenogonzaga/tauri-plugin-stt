use crate::error::{Error, Result};

/// A Whisper model the plugin knows how to install.
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub size_mb: u32,
    /// Working set published by whisper.cpp: RAM on CPU, VRAM on GPU.
    pub required_memory_mb: u32,
    pub tier: &'static str,
}

const fn model(
    id: &'static str,
    display_name: &'static str,
    size_mb: u32,
    required_memory_mb: u32,
    tier: &'static str,
) -> ModelSpec {
    ModelSpec {
        id,
        display_name,
        size_mb,
        required_memory_mb,
        tier,
    }
}

/// Ordered from smallest to largest, which is how the UI lists them.
pub const CATALOGUE: &[ModelSpec] = &[
    model("tiny", "Tiny", 75, 1024, "fastest"),
    model("tiny.en", "Tiny (English)", 75, 1024, "fastest"),
    model("base", "Base", 142, 1024, "balanced"),
    model("base.en", "Base (English)", 142, 1024, "balanced"),
    model("small", "Small", 466, 2048, "accurate"),
    model("small.en", "Small (English)", 466, 2048, "accurate"),
    model("medium", "Medium", 1500, 5120, "very accurate"),
    model("medium.en", "Medium (English)", 1500, 5120, "very accurate"),
    // Pruned large-v3 decoder: faster than `medium`, almost as accurate.
    model(
        "large-v3-turbo",
        "Large v3 Turbo",
        1620,
        3584,
        "fast & accurate",
    ),
    model("large-v3", "Large v3", 3000, 10240, "most accurate"),
];

impl ModelSpec {
    pub fn file_name(&self) -> String {
        format!("ggml-{}.bin", self.id)
    }

    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{}",
            self.file_name()
        )
    }

    pub fn is_english_only(&self) -> bool {
        self.id.ends_with(".en")
    }

    /// The suggested default for a first-time user.
    pub fn is_recommended(&self) -> bool {
        self.id == "base"
    }

    /// Multi-gigabyte models, hidden unless the caller asks for them.
    pub fn is_advanced(&self) -> bool {
        self.id.starts_with("large")
    }

    /// The published requirement plus 30% for everything else on the machine:
    /// a model running right at its floor swaps on macOS and gets OOM-killed
    /// on low-end Linux.
    pub fn memory_needed_mb(&self) -> u32 {
        self.required_memory_mb * 13 / 10
    }

    /// Whether a machine with `host_mb` of RAM can run this model.
    pub fn fits(&self, host_mb: u32) -> bool {
        host_mb >= self.memory_needed_mb()
    }
}

pub fn find(id: &str) -> Result<&'static ModelSpec> {
    CATALOGUE
        .iter()
        .find(|spec| spec.id == id)
        .ok_or_else(|| Error::UnknownModel(id.into()))
}

/// Total physical RAM. Also a fair proxy for GPU inference, where memory is
/// either unified or no larger than this.
pub fn system_memory_mb() -> u32 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    u32::try_from(system.total_memory() / (1024 * 1024)).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_one_model_is_recommended() {
        let ids: std::collections::HashSet<_> = CATALOGUE.iter().map(|spec| spec.id).collect();
        assert_eq!(ids.len(), CATALOGUE.len());
        let recommended = CATALOGUE.iter().filter(|spec| spec.is_recommended());
        assert_eq!(recommended.count(), 1);
    }

    #[test]
    fn an_unknown_id_is_rejected() {
        assert_eq!(find("base").unwrap().file_name(), "ggml-base.bin");
        assert!(matches!(find("../base"), Err(Error::UnknownModel(_))));
    }

    #[test]
    fn the_memory_gate_leaves_headroom() {
        let tiny = find("tiny").unwrap();
        assert!(!tiny.fits(1330));
        assert!(tiny.fits(1331));
    }

    #[test]
    fn reports_the_memory_of_this_machine() {
        assert!(system_memory_mb() > 512);
    }
}
