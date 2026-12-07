//! SQLite Take History & Director Pinning Store.
//!
//! Keeps non-destructive take stacks (`Take #1..#N`) per dialogue `line_id`,
//! QC traffic-light metrics, pinned takes, and chapter-level QC alert queries.

use crate::CoreResult;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TakeRecord {
    pub take_id: String,
    pub line_id: String,
    pub chapter_id: String,
    pub speaker: String,
    pub take_index: i64,
    pub content_hash: String,
    pub seed: u64,
    pub temperature: f32,
    pub acting_mode: String,
    pub audio_path: String,
    pub sample_rate: u32,
    pub duration_sec: f32,
    pub qc_score: f32,
    pub campp_cosine: Option<f32>,
    pub asr_cer: Option<f32>,
    pub lufs: Option<f32>,
    pub true_peak_dbtp: Option<f32>,
    pub qc_status: String, // "green" | "yellow" | "red"
    pub qc_flags: Vec<String>,
    pub pinned: bool,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterTakeSummary {
    pub chapter_id: String,
    pub total_takes: usize,
    pub distinct_lines: usize,
    pub pinned_lines: usize,
    pub red_lines: usize,
    pub yellow_lines: usize,
    pub green_lines: usize,
}

pub struct TakeStore {
    conn: Connection,
}

impl TakeStore {
    pub fn open(db_path: &Path) -> CoreResult<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> CoreResult<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> CoreResult<()> {
        self.conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS takes (
                take_id        TEXT PRIMARY KEY,
                line_id        TEXT NOT NULL,
                chapter_id     TEXT NOT NULL,
                speaker        TEXT NOT NULL,
                take_index     INTEGER NOT NULL,
                content_hash   TEXT NOT NULL,
                seed           INTEGER NOT NULL,
                temperature    REAL NOT NULL,
                acting_mode    TEXT NOT NULL,
                audio_path     TEXT NOT NULL,
                sample_rate    INTEGER NOT NULL,
                duration_sec   REAL NOT NULL,
                qc_score       REAL NOT NULL,
                campp_cosine   REAL,
                asr_cer        REAL,
                lufs           REAL,
                true_peak_dbtp REAL,
                qc_status      TEXT NOT NULL,
                qc_flags_json  TEXT NOT NULL,
                pinned         INTEGER NOT NULL DEFAULT 0,
                created_at     TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_takes_line_id ON takes(line_id);
            CREATE INDEX IF NOT EXISTS idx_takes_chapter_id ON takes(chapter_id);
            CREATE INDEX IF NOT EXISTS idx_takes_pinned ON takes(line_id, pinned);
            ",
        )?;
        Ok(())
    }

    /// Record a new non-destructive take for `line_id`, automatically assigning the next `take_index`.
    pub fn record_take(&self, mut record: TakeRecord) -> CoreResult<TakeRecord> {
        let next_idx: i64 = self.conn.query_row(
            "SELECT COALESCE(MAX(take_index), 0) + 1 FROM takes WHERE line_id = ?1",
            params![record.line_id],
            |row| row.get(0),
        )?;
        record.take_index = next_idx;
        if record.created_at.is_empty() {
            record.created_at = chrono::Utc::now().to_rfc3339();
        }
        let flags_json = serde_json::to_string(&record.qc_flags)?;
        self.conn.execute(
            "INSERT INTO takes (
                take_id, line_id, chapter_id, speaker, take_index, content_hash,
                seed, temperature, acting_mode, audio_path, sample_rate, duration_sec,
                qc_score, campp_cosine, asr_cer, lufs, true_peak_dbtp, qc_status,
                qc_flags_json, pinned, created_at
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21)",
            params![
                record.take_id,
                record.line_id,
                record.chapter_id,
                record.speaker,
                record.take_index,
                record.content_hash,
                record.seed as i64,
                record.temperature,
                record.acting_mode,
                record.audio_path,
                record.sample_rate as i64,
                record.duration_sec,
                record.qc_score,
                record.campp_cosine,
                record.asr_cer,
                record.lufs,
                record.true_peak_dbtp,
                record.qc_status,
                flags_json,
                if record.pinned { 1 } else { 0 },
                record.created_at,
            ],
        )?;
        Ok(record)
    }

    /// Pin a take as the director's chosen version for its line, atomically unpinning siblings.
    pub fn pin_take(&mut self, take_id: &str) -> CoreResult<Option<TakeRecord>> {
        let line_id: Option<String> = self
            .conn
            .query_row(
                "SELECT line_id FROM takes WHERE take_id = ?1",
                params![take_id],
                |row| row.get(0),
            )
            .optional()?;
        let Some(line_id) = line_id else {
            return Ok(None);
        };
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE takes SET pinned = 0 WHERE line_id = ?1",
            params![line_id],
        )?;
        tx.execute(
            "UPDATE takes SET pinned = 1 WHERE take_id = ?1",
            params![take_id],
        )?;
        tx.commit()?;
        self.get_take(take_id)
    }

    pub fn get_take(&self, take_id: &str) -> CoreResult<Option<TakeRecord>> {
        let row = self
            .conn
            .query_row(
                "SELECT take_id, line_id, chapter_id, speaker, take_index, content_hash,
                        seed, temperature, acting_mode, audio_path, sample_rate, duration_sec,
                        qc_score, campp_cosine, asr_cer, lufs, true_peak_dbtp, qc_status,
                        qc_flags_json, pinned, created_at
                 FROM takes WHERE take_id = ?1",
                params![take_id],
                Self::row_to_take,
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_takes_for_line(&self, line_id: &str) -> CoreResult<Vec<TakeRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT take_id, line_id, chapter_id, speaker, take_index, content_hash,
                    seed, temperature, acting_mode, audio_path, sample_rate, duration_sec,
                    qc_score, campp_cosine, asr_cer, lufs, true_peak_dbtp, qc_status,
                    qc_flags_json, pinned, created_at
             FROM takes WHERE line_id = ?1
             ORDER BY pinned DESC, qc_score DESC, take_index DESC",
        )?;
        let rows = stmt
            .query_map(params![line_id], Self::row_to_take)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn get_pinned_take(&self, line_id: &str) -> CoreResult<Option<TakeRecord>> {
        let row = self
            .conn
            .query_row(
                "SELECT take_id, line_id, chapter_id, speaker, take_index, content_hash,
                        seed, temperature, acting_mode, audio_path, sample_rate, duration_sec,
                        qc_score, campp_cosine, asr_cer, lufs, true_peak_dbtp, qc_status,
                        qc_flags_json, pinned, created_at
                 FROM takes WHERE line_id = ?1 AND pinned = 1
                 LIMIT 1",
                params![line_id],
                Self::row_to_take,
            )
            .optional()?;
        Ok(row)
    }

    pub fn list_pinned_takes_for_chapter(&self, chapter_id: &str) -> CoreResult<Vec<TakeRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT take_id, line_id, chapter_id, speaker, take_index, content_hash,
                    seed, temperature, acting_mode, audio_path, sample_rate, duration_sec,
                    qc_score, campp_cosine, asr_cer, lufs, true_peak_dbtp, qc_status,
                    qc_flags_json, pinned, created_at
             FROM takes WHERE chapter_id = ?1 AND pinned = 1
             ORDER BY line_id ASC",
        )?;
        let rows = stmt
            .query_map(params![chapter_id], Self::row_to_take)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Return the best/pinned take per line in a chapter whose QC score is below `min_score`
    /// or status is `"red"` / `"yellow"`.
    pub fn list_qc_alerts(&self, chapter_id: &str, min_score: f32) -> CoreResult<Vec<TakeRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT t.take_id, t.line_id, t.chapter_id, t.speaker, t.take_index, t.content_hash,
                    t.seed, t.temperature, t.acting_mode, t.audio_path, t.sample_rate, t.duration_sec,
                    t.qc_score, t.campp_cosine, t.asr_cer, t.lufs, t.true_peak_dbtp, t.qc_status,
                    t.qc_flags_json, t.pinned, t.created_at
             FROM takes t
             WHERE t.chapter_id = ?1
               AND t.take_id = (
                   SELECT t2.take_id FROM takes t2
                   WHERE t2.line_id = t.line_id
                   ORDER BY t2.pinned DESC, t2.qc_score DESC, t2.take_index DESC
                   LIMIT 1
               )
               AND (t.qc_score < ?2 OR t.qc_status IN ('red', 'yellow'))
             ORDER BY t.qc_score ASC",
        )?;
        let rows = stmt
            .query_map(params![chapter_id, min_score], Self::row_to_take)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn chapter_summary(&self, chapter_id: &str) -> CoreResult<ChapterTakeSummary> {
        let total_takes: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM takes WHERE chapter_id = ?1",
            params![chapter_id],
            |r| r.get(0),
        )?;
        let distinct_lines: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT line_id) FROM takes WHERE chapter_id = ?1",
            params![chapter_id],
            |r| r.get(0),
        )?;
        let pinned_lines: i64 = self.conn.query_row(
            "SELECT COUNT(DISTINCT line_id) FROM takes WHERE chapter_id = ?1 AND pinned = 1",
            params![chapter_id],
            |r| r.get(0),
        )?;
        let mut red_lines = 0usize;
        let mut yellow_lines = 0usize;
        let mut green_lines = 0usize;
        let mut stmt = self.conn.prepare(
            "SELECT t.qc_status FROM takes t
             WHERE t.chapter_id = ?1
               AND t.take_id = (
                   SELECT t2.take_id FROM takes t2
                   WHERE t2.line_id = t.line_id
                   ORDER BY t2.pinned DESC, t2.qc_score DESC, t2.take_index DESC
                   LIMIT 1
               )",
        )?;
        let statuses = stmt.query_map(params![chapter_id], |r| r.get::<_, String>(0))?;
        for s in statuses {
            match s?.as_str() {
                "red" => red_lines += 1,
                "yellow" => yellow_lines += 1,
                _ => green_lines += 1,
            }
        }
        Ok(ChapterTakeSummary {
            chapter_id: chapter_id.to_string(),
            total_takes: total_takes as usize,
            distinct_lines: distinct_lines as usize,
            pinned_lines: pinned_lines as usize,
            red_lines,
            yellow_lines,
            green_lines,
        })
    }

    fn row_to_take(row: &rusqlite::Row<'_>) -> rusqlite::Result<TakeRecord> {
        let flags_json: String = row.get(18)?;
        let qc_flags: Vec<String> = serde_json::from_str(&flags_json).unwrap_or_default();
        Ok(TakeRecord {
            take_id: row.get(0)?,
            line_id: row.get(1)?,
            chapter_id: row.get(2)?,
            speaker: row.get(3)?,
            take_index: row.get(4)?,
            content_hash: row.get(5)?,
            seed: row.get::<_, i64>(6)? as u64,
            temperature: row.get(7)?,
            acting_mode: row.get(8)?,
            audio_path: row.get(9)?,
            sample_rate: row.get::<_, i64>(10)? as u32,
            duration_sec: row.get(11)?,
            qc_score: row.get(12)?,
            campp_cosine: row.get(13)?,
            asr_cer: row.get(14)?,
            lufs: row.get(15)?,
            true_peak_dbtp: row.get(16)?,
            qc_status: row.get(17)?,
            qc_flags,
            pinned: row.get::<_, i64>(19)? != 0,
            created_at: row.get(20)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_take(id: &str, line_id: &str, score: f32, status: &str) -> TakeRecord {
        TakeRecord {
            take_id: id.to_string(),
            line_id: line_id.to_string(),
            chapter_id: "ch01".to_string(),
            speaker: "神代凛".to_string(),
            take_index: 0,
            content_hash: "abcdef0123456789".to_string(),
            seed: 1001,
            temperature: 0.9,
            acting_mode: "normal".to_string(),
            audio_path: format!("takes/{id}.qaa"),
            sample_rate: 48_000,
            duration_sec: 2.3,
            qc_score: score,
            campp_cosine: Some(0.85),
            asr_cer: Some(0.02),
            lufs: Some(-18.1),
            true_peak_dbtp: Some(-1.5),
            qc_status: status.to_string(),
            qc_flags: vec![],
            pinned: false,
            created_at: String::new(),
        }
    }

    #[test]
    fn take_stack_pinning_and_qc_alerts() {
        let mut store = TakeStore::open_in_memory().unwrap();
        let t1 = store
            .record_take(sample_take("t1", "ch01-L0010", 62.0, "red"))
            .unwrap();
        assert_eq!(t1.take_index, 1);
        let t2 = store
            .record_take(sample_take("t2", "ch01-L0010", 91.5, "green"))
            .unwrap();
        assert_eq!(t2.take_index, 2);

        store
            .record_take(sample_take("t3", "ch01-L0011", 55.0, "red"))
            .unwrap();

        let pinned = store.pin_take("t2").unwrap().unwrap();
        assert!(pinned.pinned);
        assert_eq!(
            store.get_pinned_take("ch01-L0010").unwrap().unwrap().take_id,
            "t2"
        );

        let alerts = store.list_qc_alerts("ch01", 75.0).unwrap();
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0].line_id, "ch01-L0011");

        let summary = store.chapter_summary("ch01").unwrap();
        assert_eq!(summary.total_takes, 3);
        assert_eq!(summary.distinct_lines, 2);
        assert_eq!(summary.pinned_lines, 1);
        assert_eq!(summary.green_lines, 1);
        assert_eq!(summary.red_lines, 1);
    }
}
