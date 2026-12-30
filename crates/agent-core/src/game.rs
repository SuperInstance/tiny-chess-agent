//! The game runner: a full legal self-play game to termination.
//!
//! One game is played by **one weight matrix** on both sides. The two sides
//! differ only in their [`SideContext`] (side bit and seed), so the game
//! digest is a function of `(weights, seed, max_plies, mode)` and nothing
//! else.
//!
//! Every ply produces a short speech token (the chess-plato "san-ish"
//! token), a reason from the closed grammar, a per-move salt and the
//! commitment `SHA-256(salt || reason)` in the room-core format.

use chess_core::types::WHITE;
use chess_core::{Move, Position, Status};
use plato_room_core::{Canonical, Commitment, Digest};

use crate::features::FeatureVector;
use crate::policy::{choose_move, score_moves, FeatureMode};
use crate::reason::{explain, ReasonRule};
use crate::side::SideContext;
use crate::splitmix::{SplitMix64, GOLDEN_GAMMA};
use crate::weights::WeightMatrix;

/// Default cap on the number of plies in a game.
pub const DEFAULT_MAX_PLIES: u16 = 200;

/// How a game ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Termination {
    /// Checkmate: the side to move has no legal move and is in check.
    Checkmate,
    /// Stalemate: the side to move has no legal move.
    Stalemate,
    /// The 50-move rule fired.
    FiftyMove,
    /// The ply cap was reached.
    MoveCap,
}

impl Termination {
    /// The termination name.
    pub const fn name(self) -> &'static str {
        match self {
            Termination::Checkmate => "checkmate",
            Termination::Stalemate => "stalemate",
            Termination::FiftyMove => "fifty-move",
            Termination::MoveCap => "move-cap",
        }
    }
}

/// One played ply.
#[derive(Clone, Debug)]
pub struct PlySummary {
    /// Ply index (0-based).
    pub ply: u16,
    /// Side that moved (0 = White, 1 = Black).
    pub side: u8,
    /// The move that was played.
    pub mv: Move,
    /// Short speech token of the move, e.g. `Nf3`.
    pub token: String,
    /// Long token of the move, e.g. `g1f3`.
    pub long_token: String,
    /// Score of the chosen move.
    pub score: i64,
    /// The reason text.
    pub reason: String,
    /// The rule behind the reason.
    pub rule: ReasonRule,
    /// The per-move salt.
    pub salt: [u8; 32],
    /// The published commitment `SHA-256(salt || reason)`.
    pub commitment: Digest,
    /// FEN of the position before the move.
    pub fen: String,
    /// Every legal move of the position, in generator order.
    pub legal: Vec<Move>,
    /// The score of every legal move, in generator order.
    pub scores: Vec<i64>,
    /// The feature vector of the chosen move.
    pub features: FeatureVector,
}

/// The result of one game.
#[derive(Clone, Debug)]
pub struct GameResult {
    /// Every ply, in order.
    pub plies: Vec<PlySummary>,
    /// How the game ended.
    pub termination: Termination,
    /// PGN-style result token (`1-0`, `0-1`, `1/2-1/2` or `*`).
    pub result: String,
    /// FEN of the final position.
    pub final_fen: String,
    /// Digest over the whole transcript.
    pub transcript: Digest,
    /// Digest of the shared weight matrix.
    pub weight_digest: Digest,
    /// The feature mode the game was played in.
    pub mode: FeatureMode,
}

/// Configuration of one game.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GameConfig {
    /// The game seed.
    pub seed: u64,
    /// Maximum number of plies.
    pub max_plies: u16,
    /// The feature mode.
    pub mode: FeatureMode,
}

impl Default for GameConfig {
    fn default() -> Self {
        GameConfig {
            seed: 1,
            max_plies: DEFAULT_MAX_PLIES,
            mode: FeatureMode::Exact,
        }
    }
}

/// Derive the per-ply commitment salt.
///
/// The salt is a pure function of `(seed, ply)`, so a replay produces the same
/// commitments. It is derived from SplitMix64, exactly like the deterministic
/// salt source of the PLATO room.
pub fn derive_salt(seed: u64, ply: u16) -> [u8; 32] {
    let mut rng = SplitMix64::new(seed ^ ((u64::from(ply) + 1).wrapping_mul(GOLDEN_GAMMA)));
    let mut out = [0u8; 32];
    for chunk in out.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    out
}

/// Digest over a whole transcript.
///
/// The digest covers, per ply: the ply index, the side, the 16-bit move, the
/// speech token, the reason text and the published commitment.
pub fn transcript_digest(plies: &[PlySummary]) -> Digest {
    let mut c = Canonical::new();
    for p in plies {
        c.u16(p.ply);
        c.u8(p.side);
        c.u16(p.mv.bits());
        c.str(&p.token);
        c.str(&p.reason);
        c.digest_bytes(&p.commitment);
    }
    c.digest()
}

/// Play one complete game with the shared weight matrix.
pub fn play_game(w: &WeightMatrix, cfg: &GameConfig) -> GameResult {
    let mut pos = Position::startpos();
    let mut plies: Vec<PlySummary> = Vec::new();
    let mut ply: u16 = 0;

    let termination = loop {
        if ply >= cfg.max_plies {
            break Termination::MoveCap;
        }
        let status = pos.status();
        if status == Status::Checkmate {
            break Termination::Checkmate;
        }
        if status == Status::Stalemate {
            break Termination::Stalemate;
        }
        if pos.is_fifty_move_draw() {
            break Termination::FiftyMove;
        }

        let scored = score_moves(w, &pos, ply, cfg.mode);
        if scored.is_empty() {
            break Termination::Stalemate;
        }
        let side = pos.side_to_move();
        let ctx = SideContext::new(cfg.seed, side);
        let mut rng = SplitMix64::new(ctx.ply_seed(ply));
        let index = match choose_move(&scored, &mut rng) {
            Some(i) => i,
            None => break Termination::Stalemate,
        };
        let chosen = scored[index];
        let mv = chosen.mv;
        let token = mv.short_token(&pos).to_string();
        let long_token = mv.long_token().to_string();
        let fen = pos.to_string();
        let parts = explain(w, &pos, mv, &chosen.features, ply, side, &mut rng);
        let reason = parts.render();
        let salt = derive_salt(cfg.seed, ply);
        let commitment = Commitment::new(salt, &reason).digest;
        plies.push(PlySummary {
            ply,
            side,
            mv,
            token,
            long_token,
            score: chosen.score,
            reason,
            rule: parts.rule,
            salt,
            commitment,
            fen,
            legal: scored.iter().map(|s| s.mv).collect(),
            scores: scored.iter().map(|s| s.score).collect(),
            features: chosen.features,
        });
        pos.make_move(mv);
        ply += 1;
    };

    let result = match termination {
        Termination::Checkmate => {
            if pos.side_to_move() == WHITE {
                "0-1"
            } else {
                "1-0"
            }
        }
        Termination::Stalemate => "1/2-1/2",
        Termination::FiftyMove | Termination::MoveCap => "*",
    };

    GameResult {
        transcript: transcript_digest(&plies),
        plies,
        termination,
        result: result.to_string(),
        final_fen: pos.to_string(),
        weight_digest: w.digest(),
        mode: cfg.mode,
    }
}

#[cfg(test)]
mod tests {
    use super::{play_game, GameConfig, Termination, DEFAULT_MAX_PLIES};
    use crate::policy::FeatureMode;
    use crate::weights::WeightMatrix;
    use chess_core::Position;

    #[test]
    fn a_game_ends_and_uses_the_same_weights_for_both_sides() {
        let w = WeightMatrix::hand_initialized();
        let g = play_game(&w, &GameConfig::default());
        assert!(!g.plies.is_empty());
        assert_eq!(g.weight_digest, w.digest());
        assert!(g.transcript.to_hex().len() == 64);
    }

    #[test]
    fn every_ply_is_legal() {
        let w = WeightMatrix::hand_initialized();
        let g = play_game(&w, &GameConfig::default());
        let mut pos = Position::startpos();
        for p in &g.plies {
            assert!(pos.is_legal(p.mv), "illegal move at ply {}", p.ply);
            pos.make_move(p.mv);
        }
    }

    #[test]
    fn the_ply_cap_is_honoured() {
        let w = WeightMatrix::hand_initialized();
        let cfg = GameConfig {
            seed: 3,
            max_plies: 5,
            mode: FeatureMode::Exact,
        };
        let g = play_game(&w, &cfg);
        assert_eq!(g.plies.len(), 5);
        assert_eq!(g.termination, Termination::MoveCap);
        assert_eq!(g.result, "*");
    }

    #[test]
    fn the_default_ply_cap_is_two_hundred() {
        assert_eq!(DEFAULT_MAX_PLIES, 200);
    }
}
