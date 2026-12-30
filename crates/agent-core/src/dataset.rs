//! Dataset rows: one JSONL line per played ply.
//!
//! A row carries everything a later distillation run needs:
//!
//! ```text
//! fen, ply, side, token, chosen, reason, rule, commitment, salt,
//! weight_digest, legal_moves[], scores[]
//! ```
//!
//! The rows are written with the house JSON escaping rules
//! ([`crate::json`]), so the file is byte-stable: the same game always
//! produces the same bytes.

use std::io::Write;

use crate::game::GameResult;
use crate::json::Json;

/// One dataset row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetRow {
    /// FEN of the position before the move.
    pub fen: String,
    /// Ply index.
    pub ply: u16,
    /// Side that moved (0 = White, 1 = Black).
    pub side: u8,
    /// Short speech token of the chosen move.
    pub token: String,
    /// Long token of the chosen move.
    pub chosen: String,
    /// The reason text.
    pub reason: String,
    /// The rule behind the reason.
    pub rule: String,
    /// Hex commitment of the reason.
    pub commitment: String,
    /// Hex salt of the commitment.
    pub salt: String,
    /// Hex digest of the shared weight matrix.
    pub weight_digest: String,
    /// Long tokens of every legal move.
    pub legal_moves: Vec<String>,
    /// Score of every legal move, in the same order.
    pub scores: Vec<i64>,
}

impl DatasetRow {
    /// The row as one compact JSON object.
    pub fn to_json(&self) -> String {
        let legal = Json::Array(
            self.legal_moves
                .iter()
                .map(|m| Json::string(m.clone()))
                .collect(),
        );
        let scores = Json::Array(self.scores.iter().map(|&s| Json::Int(s)).collect());
        Json::obj(vec![
            ("fen", Json::string(self.fen.clone())),
            ("ply", Json::UInt(u64::from(self.ply))),
            ("side", Json::UInt(u64::from(self.side))),
            ("token", Json::string(self.token.clone())),
            ("chosen", Json::string(self.chosen.clone())),
            ("reason", Json::string(self.reason.clone())),
            ("rule", Json::string(self.rule.clone())),
            ("commitment", Json::string(self.commitment.clone())),
            ("salt", Json::string(self.salt.clone())),
            ("weight_digest", Json::string(self.weight_digest.clone())),
            ("legal_moves", legal),
            ("scores", scores),
        ])
        .to_compact()
    }
}

/// Build the dataset rows of one game.
pub fn rows_from_game(game: &GameResult) -> Vec<DatasetRow> {
    let weight_digest = game.weight_digest.to_hex();
    game.plies
        .iter()
        .map(|p| {
            let mut legal_moves = Vec::with_capacity(p.legal.len());
            for &mv in &p.legal {
                legal_moves.push(mv.long_token().to_string());
            }
            DatasetRow {
                fen: p.fen.clone(),
                ply: p.ply,
                side: p.side,
                token: p.token.clone(),
                chosen: p.long_token.clone(),
                reason: p.reason.clone(),
                rule: p.rule.name().to_string(),
                commitment: p.commitment.to_hex(),
                salt: hex(&p.salt),
                weight_digest: weight_digest.clone(),
                legal_moves,
                scores: p.scores.clone(),
            }
        })
        .collect()
}

/// Lowercase hex of a byte string.
pub fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Write rows as JSONL (one compact JSON object per line).
pub fn write_jsonl<W: Write>(out: &mut W, rows: &[DatasetRow]) -> std::io::Result<()> {
    for row in rows {
        out.write_all(row.to_json().as_bytes())?;
        out.write_all(b"\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{rows_from_game, write_jsonl};
    use crate::game::{play_game, GameConfig};
    use crate::weights::WeightMatrix;

    #[test]
    fn a_game_produces_one_row_per_ply() {
        let w = WeightMatrix::hand_initialized();
        let g = play_game(&w, &GameConfig::default());
        let rows = rows_from_game(&g);
        assert_eq!(rows.len(), g.plies.len());
        let mut buf: Vec<u8> = Vec::new();
        write_jsonl(&mut buf, &rows).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert_eq!(text.lines().count(), rows.len());
        assert!(text.starts_with("{\"fen\":"));
    }

    #[test]
    fn rows_are_byte_stable() {
        let w = WeightMatrix::hand_initialized();
        let g = play_game(&w, &GameConfig::default());
        let rows = rows_from_game(&g);
        let mut a: Vec<u8> = Vec::new();
        let mut b: Vec<u8> = Vec::new();
        write_jsonl(&mut a, &rows).unwrap();
        write_jsonl(&mut b, &rows).unwrap();
        assert_eq!(a, b);
    }
}
