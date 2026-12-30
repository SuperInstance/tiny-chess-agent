//! The shared weight store.
//!
//! One [`WeightMatrix`] holds every decision weight the agent has: the
//! piece-square tables, the material values, the linear feature weights and
//! the reason-rule weights. **Both sides of a game use the same matrix**, so
//! the "model digest" of a game is the digest of this one structure, whatever
//! side is playing.
//!
//! # Layout and counting
//!
//! | block | shape | count |
//! |-------|-------|-------|
//! | piece-square tables | 6 kinds x 64 squares, `i32` | 384 |
//! | material values | 6 kinds, `i32` | 6 |
//! | linear feature weights | 32 features, `i32` | 32 |
//! | reason-rule weights | 13 rules, `i32` | 13 |
//! | **total** | | **435** (`1_740` bytes) |
//!
//! # Canonical encoding and digest
//!
//! The digest follows the house pattern of `weight-journal`
//! (`weight-journal/src/encoding.rs`) and `plato-room-core`
//! (`plato-room-core/src/canonical.rs`): a magic string, a version byte, a
//! count and then the weights in a fixed order, hashed with SHA-256. The
//! encoding is a pure function of the weights, so the same matrix always has
//! the same digest, in debug and in release builds alike.
//!
//! # Piece-square tables
//!
//! The tables are the classic hand-initialised simplified evaluation tables,
//! stored **rank 8 first** (the order they are usually printed in). White
//! reads a square with `row = 7 - rank`, Black reads it with `row = rank`
//! and the same file: the tables are mirrored by rank only, so the *same*
//! weights serve both sides.

use chess_core::types::{file_of, rank_of, WHITE};
use plato_room_core::{Canonical, Digest};

use crate::features::{
    FEATURE_LEN, F_ATTACKERS, F_CAPTURE_UNDEFENDED, F_CASTLE_RIGHTS, F_DEFENDERS, F_DEVELOPED,
    F_ENEMY_KING_ATTACKERS, F_GIVES_CHECK, F_IN_CHECK_NOW, F_IS_CASTLE, F_IS_CENTRAL,
    F_IS_DOUBLE_PUSH, F_IS_EP, F_ON_EDGE, F_OWN_KING_ATTACKERS, F_PAWN_ADVANCE,
    F_PIECE_COUNT_DELTA, F_PIECE_MOBILITY, F_TO_CENTER_DIST,
};
use crate::reason::RULE_COUNT;

/// Number of piece kinds with a piece-square table.
pub const PST_KINDS: usize = 6;

/// Squares per piece-square table.
pub const PST_SQUARES: usize = 64;

/// Magic bytes at the start of the canonical weight encoding.
pub const CANONICAL_MAGIC: &[u8; 4] = b"TCAW";

/// Version byte of the canonical weight encoding.
pub const CANONICAL_VERSION: u8 = 1;

/// Piece-square table for pawns, rank 8 first.
pub const PST_PAWN: [i32; PST_SQUARES] = [
    0, 0, 0, 0, 0, 0, 0, 0, //
    50, 50, 50, 50, 50, 50, 50, 50, //
    10, 10, 20, 30, 30, 20, 10, 10, //
    5, 5, 10, 25, 25, 10, 5, 5, //
    0, 0, 0, 20, 20, 0, 0, 0, //
    5, -5, -10, 0, 0, -10, -5, 5, //
    5, 10, 10, -20, -20, 10, 10, 5, //
    0, 0, 0, 0, 0, 0, 0, 0,
];

/// Piece-square table for knights, rank 8 first.
pub const PST_KNIGHT: [i32; PST_SQUARES] = [
    -50, -40, -30, -30, -30, -30, -40, -50, //
    -40, -20, 0, 0, 0, 0, -20, -40, //
    -30, 0, 10, 15, 15, 10, 0, -30, //
    -30, 5, 15, 20, 20, 15, 5, -30, //
    -30, 0, 15, 20, 20, 15, 0, -30, //
    -30, 5, 10, 15, 15, 10, 5, -30, //
    -40, -20, 0, 5, 5, 0, -20, -40, //
    -50, -40, -30, -30, -30, -30, -40, -50,
];

/// Piece-square table for bishops, rank 8 first.
pub const PST_BISHOP: [i32; PST_SQUARES] = [
    -20, -10, -10, -10, -10, -10, -10, -20, //
    -10, 0, 0, 0, 0, 0, 0, -10, //
    -10, 0, 5, 10, 10, 5, 0, -10, //
    -10, 5, 5, 10, 10, 5, 5, -10, //
    -10, 0, 10, 10, 10, 10, 0, -10, //
    -10, 10, 10, 10, 10, 10, 10, -10, //
    -10, 5, 0, 0, 0, 0, 5, -10, //
    -20, -10, -10, -10, -10, -10, -10, -20,
];

/// Piece-square table for rooks, rank 8 first.
pub const PST_ROOK: [i32; PST_SQUARES] = [
    0, 0, 0, 5, 5, 0, 0, 0, //
    -5, 0, 0, 0, 0, 0, 0, -5, //
    -5, 0, 0, 0, 0, 0, 0, -5, //
    -5, 0, 0, 0, 0, 0, 0, -5, //
    -5, 0, 0, 0, 0, 0, 0, -5, //
    -5, 0, 0, 0, 0, 0, 0, -5, //
    5, 10, 10, 10, 10, 10, 10, 5, //
    0, 0, 0, 0, 0, 0, 0, 0,
];

/// Piece-square table for queens, rank 8 first.
pub const PST_QUEEN: [i32; PST_SQUARES] = [
    -20, -10, -10, -5, -5, -10, -10, -20, //
    -10, 0, 0, 0, 0, 0, 0, -10, //
    -10, 0, 5, 5, 5, 5, 0, -10, //
    -5, 0, 5, 5, 5, 5, 0, -5, //
    0, 0, 5, 5, 5, 5, 0, -5, //
    -10, 5, 5, 5, 5, 5, 0, -10, //
    -10, 0, 5, 0, 0, 0, 0, -10, //
    -20, -10, -10, -5, -5, -10, -10, -20,
];

/// Piece-square table for kings, rank 8 first.
pub const PST_KING: [i32; PST_SQUARES] = [
    -30, -40, -40, -50, -50, -40, -40, -30, //
    -30, -40, -40, -50, -50, -40, -40, -30, //
    -30, -40, -40, -50, -50, -40, -40, -30, //
    -30, -40, -40, -50, -50, -40, -40, -30, //
    -20, -30, -30, -40, -40, -30, -30, -20, //
    -10, -20, -20, -20, -20, -20, -20, -10, //
    20, 20, 0, 0, 0, 0, 20, 20, //
    20, 30, 10, 0, 0, 10, 30, 20,
];

/// Material values per kind, in the same units as the piece-square tables.
pub const MATERIAL: [i32; PST_KINDS] = [100, 320, 330, 500, 900, 0];

/// The shared weight matrix.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightMatrix {
    /// Piece-square tables, indexed by `kind - 1`, stored rank 8 first.
    pub pst: [[i32; PST_SQUARES]; PST_KINDS],
    /// Material value per kind, indexed by `kind - 1`.
    pub material: [i32; PST_KINDS],
    /// Linear feature weights, indexed by the `F_*` feature constants.
    pub linear: [i32; FEATURE_LEN],
    /// Reason-rule weights, indexed by `ReasonRule::index()`.
    pub rules: [i32; RULE_COUNT],
}

impl WeightMatrix {
    /// The hand-initialised weight matrix used by the shipped agent.
    ///
    /// The values are the classic simplified evaluation tables plus a small,
    /// hand-tuned set of threat terms. They are plain integers: no learning
    /// step, no floating point, no external data.
    pub fn hand_initialized() -> WeightMatrix {
        WeightMatrix {
            pst: [
                PST_PAWN, PST_KNIGHT, PST_BISHOP, PST_ROOK, PST_QUEEN, PST_KING,
            ],
            material: MATERIAL,
            linear: linear_weights(),
            rules: rule_weights(),
        }
    }

    /// Number of weights in the matrix.
    pub fn weight_count(&self) -> usize {
        PST_KINDS * PST_SQUARES + PST_KINDS + FEATURE_LEN + RULE_COUNT
    }

    /// Size of the matrix in bytes (`i32` weights).
    pub fn weight_bytes(&self) -> usize {
        self.weight_count() * 4
    }

    /// Piece-square value of a piece kind on a square, for one side.
    ///
    /// The table is mirrored by rank for Black, so both sides read the same
    /// weights.
    pub fn pst_value(&self, kind: u8, sq: u8, side: u8) -> i32 {
        if kind == 0 || kind as usize > PST_KINDS {
            return 0;
        }
        let file = file_of(sq) as usize;
        let rank = rank_of(sq) as usize;
        let row = if side == WHITE { 7 - rank } else { rank };
        self.pst[kind as usize - 1][row * 8 + file]
    }

    /// Canonical byte encoding of the matrix.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut c = Canonical::new();
        c.bytes(CANONICAL_MAGIC);
        c.u8(CANONICAL_VERSION);
        c.u32(self.weight_count() as u32);
        for row in self.pst.iter() {
            for &w in row.iter() {
                c.u32(w as u32);
            }
        }
        for &w in self.material.iter() {
            c.u32(w as u32);
        }
        for &w in self.linear.iter() {
            c.u32(w as u32);
        }
        for &w in self.rules.iter() {
            c.u32(w as u32);
        }
        c.finish()
    }

    /// SHA-256 digest of the canonical encoding.
    pub fn digest(&self) -> Digest {
        Digest::of(&self.canonical_bytes())
    }

    /// Lowercase hex form of the digest.
    pub fn digest_hex(&self) -> String {
        self.digest().to_hex()
    }
}

impl Default for WeightMatrix {
    fn default() -> Self {
        WeightMatrix::hand_initialized()
    }
}

/// The linear feature weights, indexed by the `F_*` constants.
fn linear_weights() -> [i32; FEATURE_LEN] {
    let mut w = [0i32; FEATURE_LEN];
    w[F_TO_CENTER_DIST] = -10;
    w[F_GIVES_CHECK] = 35;
    w[F_IN_CHECK_NOW] = 12;
    w[F_IS_DOUBLE_PUSH] = 6;
    w[F_IS_CASTLE] = 30;
    w[F_IS_EP] = 14;
    w[F_PIECE_MOBILITY] = 2;
    w[F_DEFENDERS] = 8;
    w[F_ATTACKERS] = -20;
    w[F_OWN_KING_ATTACKERS] = -35;
    w[F_ENEMY_KING_ATTACKERS] = 14;
    w[F_CAPTURE_UNDEFENDED] = 10;
    w[F_DEVELOPED] = 20;
    w[F_PAWN_ADVANCE] = 7;
    w[F_IS_CENTRAL] = 24;
    w[F_CASTLE_RIGHTS] = 4;
    w[F_ON_EDGE] = -10;
    w[F_PIECE_COUNT_DELTA] = 3;
    w
}

/// The reason-rule weights, indexed by `ReasonRule::index()`.
fn rule_weights() -> [i32; RULE_COUNT] {
    use crate::reason::ReasonRule::*;
    let mut w = [0i32; RULE_COUNT];
    w[Capture as usize] = 30;
    w[Check as usize] = 34;
    w[Develop as usize] = 26;
    w[Centralize as usize] = 22;
    w[KingSafety as usize] = 28;
    w[HangingMaterial as usize] = 24;
    w[Promote as usize] = 40;
    w[Castle as usize] = 36;
    w[EnPassant as usize] = 26;
    w[DoublePush as usize] = 12;
    w[Threat as usize] = 18;
    w[Defend as usize] = 20;
    w[Quiet as usize] = 0;
    w
}

#[cfg(test)]
mod tests {
    use super::{WeightMatrix, CANONICAL_MAGIC, CANONICAL_VERSION, PST_KINDS, PST_SQUARES};
    use crate::features::FEATURE_LEN;
    use crate::reason::{ReasonRule, RULE_COUNT};
    use chess_core::types::{BLACK, KNIGHT, PAWN, WHITE};

    #[test]
    fn weight_count_matches_the_documented_total() {
        let w = WeightMatrix::hand_initialized();
        assert_eq!(w.weight_count(), 435);
        assert_eq!(w.weight_bytes(), 1740);
        assert_eq!(
            PST_KINDS * PST_SQUARES + PST_KINDS + FEATURE_LEN + RULE_COUNT,
            435
        );
    }

    #[test]
    fn digest_is_stable_across_calls() {
        let w = WeightMatrix::hand_initialized();
        assert_eq!(w.digest_hex(), w.digest_hex());
        assert_eq!(w.digest_hex().len(), 64);
    }

    #[test]
    fn canonical_encoding_starts_with_magic_and_version() {
        let w = WeightMatrix::hand_initialized();
        let bytes = w.canonical_bytes();
        // The magic is length-prefixed (u32), then the version byte.
        assert_eq!(&bytes[..4], &[4u8, 0, 0, 0]);
        assert_eq!(&bytes[4..8], CANONICAL_MAGIC);
        assert_eq!(bytes[8], CANONICAL_VERSION);
    }

    #[test]
    fn changing_any_weight_changes_the_digest() {
        let base = WeightMatrix::hand_initialized();
        let mut other = base.clone();
        other.linear[0] += 1;
        assert_ne!(base.digest(), other.digest());
        let mut third = base.clone();
        third.pst[0][0] += 1;
        assert_ne!(base.digest(), third.digest());
        let mut fourth = base.clone();
        fourth.rules[ReasonRule::Quiet as usize] = 1;
        assert_ne!(base.digest(), fourth.digest());
    }

    #[test]
    fn piece_square_tables_are_mirrored_by_rank() {
        let w = WeightMatrix::hand_initialized();
        // A white pawn on e2 (index 12) reads row 6 of the rank-8-first table.
        let white_e2 = w.pst_value(PAWN, 12, WHITE);
        // A black pawn on e7 (index 52) reads the same table row.
        let black_e7 = w.pst_value(PAWN, 52, BLACK);
        assert_eq!(white_e2, black_e7);
        // The classic rank-2 row of the pawn table: e2 is worth -20.
        assert_eq!(white_e2, -20);
    }

    #[test]
    fn knights_prefer_the_centre() {
        let w = WeightMatrix::hand_initialized();
        assert!(w.pst_value(KNIGHT, 27, WHITE) > w.pst_value(KNIGHT, 0, WHITE));
    }
}
