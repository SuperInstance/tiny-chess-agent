//! The policy head: score every legal move and pick one deterministically.
//!
//! The score of a move is
//!
//! ```text
//! score = pst(piece kind, destination, side)
//!       + material(captured kind)          (when the move captures)
//!       + material(promoted kind)          (when the move promotes)
//!       + sum_i linear[i] * feature[i]     (exact mode)
//!         or TERNARY_SCALE * sum_i sign(linear[i]) * sign(feature[i])  (ternary mode)
//! ```
//!
//! Every term is an integer. The accumulation is `i64`; there is no floating
//! point in the decision path.
//!
//! The choice is a deterministic argmax: the best score wins, and ties are
//! broken by one draw from the side-seeded SplitMix64 stream. The same
//! weights and the same seeds always give the same move.

use chess_core::types::kind_of_state;
use chess_core::{Move, Position};

use crate::features::{
    features_for_move, FeatureVector, F_CAPTURED_KIND, F_IS_CAPTURE, F_PROMO_KIND,
};
use crate::splitmix::SplitMix64;
use crate::ternary::ternary_dot;
use crate::weights::WeightMatrix;

/// Divisor applied to the material gain of a capture or a promotion.
///
/// The material values are centipawn-style (a pawn is 100). The gain is
/// divided by this factor so that a greedy capture does not outweigh every
/// positional term: with a divisor of 2 the positional terms (piece-square
/// tables, threats, king safety) stay in the same ballpark as the material
/// term and the games stay varied.
pub const MATERIAL_SCALE: i64 = 2;

/// Grid of the policy scores.
///
/// The policy head compares *quantized* scores: a score is rounded down to a
/// multiple of this quantum before the argmax. Moves that land on the same
/// grid point tie, and the seeded tie-break picks among them. This keeps the
/// head a deterministic argmax (no jitter is ever added to a score) while
/// making the side seed matter, exactly as the seed/entry-point ablation of
/// the chess-plato design asks for.
pub const SCORE_QUANTUM: i64 = 16;

/// Round a score down onto the score grid.
pub fn quantize(score: i64) -> i64 {
    score.div_euclid(SCORE_QUANTUM)
}

/// How the linear part of the score is computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FeatureMode {
    /// Exact integer dot product: `sum_i linear[i] * feature[i]`.
    #[default]
    Exact,
    /// Ternary mode: the sign projection of the same weights against the sign
    /// quantization of the features, using the de-04 trit packing.
    Ternary,
}

impl FeatureMode {
    /// Parse a mode name (`exact` or `ternary`).
    pub fn from_name(name: &str) -> Option<FeatureMode> {
        match name {
            "exact" => Some(FeatureMode::Exact),
            "ternary" => Some(FeatureMode::Ternary),
            _ => None,
        }
    }

    /// The mode name.
    pub const fn name(self) -> &'static str {
        match self {
            FeatureMode::Exact => "exact",
            FeatureMode::Ternary => "ternary",
        }
    }
}

/// One legal move with its score and feature vector.
#[derive(Clone, Copy, Debug)]
pub struct ScoredMove {
    /// The move.
    pub mv: Move,
    /// Its integer score.
    pub score: i64,
    /// The feature vector the score was computed from.
    pub features: FeatureVector,
}

/// Score one move.
pub fn score_move(
    w: &WeightMatrix,
    pos: &Position,
    mv: Move,
    f: &FeatureVector,
    mode: FeatureMode,
) -> i64 {
    let us = pos.side_to_move();
    let kind = kind_of_state(pos.piece_at(mv.from()));
    let mut score = i64::from(w.pst_value(kind, mv.to(), us));
    if f.get(F_IS_CAPTURE) == 1 {
        let captured = f.get(F_CAPTURED_KIND) as usize;
        if captured >= 1 && captured <= w.material.len() {
            score += i64::from(w.material[captured - 1]) / MATERIAL_SCALE;
        }
    }
    if f.get(F_PROMO_KIND) > 0 {
        let promoted = f.get(F_PROMO_KIND) as usize;
        if promoted >= 1 && promoted <= w.material.len() {
            score += i64::from(w.material[promoted - 1]) / MATERIAL_SCALE;
        }
    }
    match mode {
        FeatureMode::Exact => {
            for (i, &x) in f.v.iter().enumerate() {
                score += i64::from(w.linear[i]) * i64::from(x);
            }
        }
        FeatureMode::Ternary => {
            score += i64::from(ternary_dot(&w.linear, &f.v));
        }
    }
    score
}

/// Score every legal move of a position, in move-generator order.
pub fn score_moves(
    w: &WeightMatrix,
    pos: &Position,
    ply: u16,
    mode: FeatureMode,
) -> Vec<ScoredMove> {
    let legal = pos.legal_moves();
    let mut out = Vec::with_capacity(legal.len());
    for &mv in legal.as_slice() {
        let features = features_for_move(pos, mv, ply);
        let score = score_move(w, pos, mv, &features, mode);
        out.push(ScoredMove {
            mv,
            score,
            features,
        });
    }
    out
}

/// Pick the index of the move to play.
///
/// The best score wins. When several moves share the best score, one draw
/// from `rng` selects among them; the order of the ties is the order of the
/// move list, so the choice is fully determined by the weights and the seed.
pub fn choose_move(scored: &[ScoredMove], rng: &mut SplitMix64) -> Option<usize> {
    if scored.is_empty() {
        return None;
    }
    let mut best_score = quantize(scored[0].score);
    for m in scored.iter() {
        let q = quantize(m.score);
        if q > best_score {
            best_score = q;
        }
    }
    let mut ties = 0usize;
    for m in scored.iter() {
        if quantize(m.score) == best_score {
            ties += 1;
        }
    }
    if ties == 1 {
        return scored.iter().position(|m| quantize(m.score) == best_score);
    }
    let pick = rng.below(ties as u64) as usize;
    let mut seen = 0usize;
    for (i, m) in scored.iter().enumerate() {
        if quantize(m.score) == best_score {
            if seen == pick {
                return Some(i);
            }
            seen += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{choose_move, score_moves, FeatureMode};
    use crate::splitmix::SplitMix64;
    use crate::weights::WeightMatrix;
    use chess_core::Position;

    #[test]
    fn scores_every_legal_move() {
        let w = WeightMatrix::hand_initialized();
        let pos = Position::startpos();
        let scored = score_moves(&w, &pos, 0, FeatureMode::Exact);
        assert_eq!(scored.len(), pos.legal_moves().len());
        for m in &scored {
            assert!(pos.is_legal(m.mv));
        }
    }

    #[test]
    fn the_choice_is_deterministic_for_a_seed() {
        let w = WeightMatrix::hand_initialized();
        let pos = Position::startpos();
        let scored = score_moves(&w, &pos, 0, FeatureMode::Exact);
        let mut a = SplitMix64::new(11);
        let mut b = SplitMix64::new(11);
        assert_eq!(choose_move(&scored, &mut a), choose_move(&scored, &mut b));
    }

    #[test]
    fn the_ternary_mode_scores_too() {
        let w = WeightMatrix::hand_initialized();
        let pos = Position::startpos();
        let scored = score_moves(&w, &pos, 0, FeatureMode::Ternary);
        assert!(!scored.is_empty());
    }

    #[test]
    fn an_empty_list_has_no_choice() {
        let mut rng = SplitMix64::new(1);
        assert_eq!(choose_move(&[], &mut rng), None);
    }
}
