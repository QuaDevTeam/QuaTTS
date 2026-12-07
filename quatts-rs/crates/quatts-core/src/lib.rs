//! Core domain types, bilingual ZH+JA QVML compiler, QuaScript (.qs) extractor,
//! portable `.qvoice` v2 voice-card persistence, SQLite Take history store, and
//! zero-copy `quaaudio` `.qaa`/`.qaab` bridges for QuaTTS (Track 1).

pub mod audio_io;
pub mod qs;
pub mod qvml;
pub mod qvoice;
pub mod store;

use std::path::Path;
use thiserror::Error;

/// Required Fish Audio Community License v1.0 attribution notice.
pub const FISH_AUDIO_ATTRIBUTION: &str = "Built with Fish Audio";

/// License identifier embedded into `.qvoice` metadata, CLI output, and daemon status.
pub const FISH_AUDIO_LICENSE_ID: &str = "Fish Audio Community License v1.0";

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("QuaAudio codec error: {0}")]
    QuaAudio(String),
    #[error("WAV error: {0}")]
    Wav(String),
    #[error("Invalid .qvoice card: {0}")]
    InvalidQVoice(String),
    #[error("Compliance firewall violation: {0}")]
    ComplianceFirewall(String),
}

pub type CoreResult<T> = Result<T, CoreError>;

/// Enforces the strict Track 1 / Track 2 zero-distillation firewall:
/// Fish Audio Drama 3 generated outputs MUST NEVER be written into
/// QuaTTS's `data/` or `training/` directories.
pub fn assert_not_track2_path(path: &Path) -> CoreResult<()> {
    let normalized = path.to_string_lossy().replace('\\', "/");
    for forbidden in ["/quatts/data/", "/quatts/training/", "/data/canonical/"] {
        if normalized.contains(forbidden)
            || normalized.ends_with("/quatts/data")
            || normalized.ends_with("/quatts/training")
        {
            return Err(CoreError::ComplianceFirewall(format!(
                "Refusing to write Drama 3 audio or metadata into Track 2 directory ({normalized}). \
                 Fish Audio Community License v1.0 prohibits feeding Drama 3 outputs into training/data."
            )));
        }
    }
    Ok(())
}
