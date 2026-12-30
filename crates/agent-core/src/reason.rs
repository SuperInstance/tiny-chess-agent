//! The reason layer: a compact template grammar over a closed rule vocabulary.
//!
//! # Grammar
//!
//! ```text
//! reason  := side SP ply SP rule [ SP detail ]
//! side    := "white" | "black"
//! ply     := "p" DIGITS          (the ply the move was played on)
//! rule    := one of the 13 rule names below
//! detail  := one of the 12 detail words below
//! ```
//!
//! Example: `white p12 capture pawn`.
//!
//! The rule vocabulary is taken from the move types of `chess-core`
//! (capture, check, double push, promotion, castling, en passant) plus the
//! positional rules the reason layer can talk about (develop, centralize,
//! king safety, hanging material, threat, defend, quiet).
//!
//! # Shared weights
//!
//! The rule that is picked is chosen by the **same weight matrix** that scores
//! the moves: the per-rule weights live in [`crate::weights::WeightMatrix`]
//! and are read from there. The only side-specific input is the side bit and
//! the side seed used for tie-breaking; the weights themselves are identical
//! for White and Black.

use chess_core::types::{file_of, BLACK, KING, WHITE};
use chess_core::{Move, Position};

use crate::features::{
    count_attackers, is_central_square, piece_attack_squares, side_word, F_CAPTURED_KIND,
    F_DEVELOPED, F_ENEMY_KING_ATTACKERS, F_GIVES_CHECK, F_IN_CHECK_NOW, F_IS_CASTLE, F_IS_CENTRAL,
    F_IS_DOUBLE_PUSH, F_IS_EP, F_OWN_KING_ATTACKERS, F_PIECE_KIND,
};
use crate::splitmix::SplitMix64;
use crate::weights::WeightMatrix;

/// Number of reason rules in the vocabulary.
pub const RULE_COUNT: usize = 13;

/// The rule vocabulary of the reason layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReasonRule {
    /// The move captures a piece.
    Capture,
    /// The move gives check.
    Check,
    /// A knight or bishop leaves the home rank.
    Develop,
    /// The move goes to a central square.
    Centralize,
    /// The move improves the mover's king safety.
    KingSafety,
    /// The move attacks enemy material that hangs.
    HangingMaterial,
    /// The move promotes a pawn.
    Promote,
    /// The move castles.
    Castle,
    /// The move captures en passant.
    EnPassant,
    /// The move is a double pawn push.
    DoublePush,
    /// The move forks two enemy pieces.
    Threat,
    /// The move defends a friendly piece.
    Defend,
    /// Nothing special: the fallback rule.
    Quiet,
}

impl ReasonRule {
    /// Every rule, in index order.
    pub const ALL: [ReasonRule; RULE_COUNT] = [
        ReasonRule::Capture,
        ReasonRule::Check,
        ReasonRule::Develop,
        ReasonRule::Centralize,
        ReasonRule::KingSafety,
        ReasonRule::HangingMaterial,
        ReasonRule::Promote,
        ReasonRule::Castle,
        ReasonRule::EnPassant,
        ReasonRule::DoublePush,
        ReasonRule::Threat,
        ReasonRule::Defend,
        ReasonRule::Quiet,
    ];

    /// Index of the rule inside the weight matrix.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The rule name used in the reason grammar.
    pub const fn name(self) -> &'static str {
        match self {
            ReasonRule::Capture => "capture",
            ReasonRule::Check => "check",
            ReasonRule::Develop => "develop",
            ReasonRule::Centralize => "centralize",
            ReasonRule::KingSafety => "king-safety",
            ReasonRule::HangingMaterial => "hanging-material",
            ReasonRule::Promote => "promote",
            ReasonRule::Castle => "castle",
            ReasonRule::EnPassant => "ep-capture",
            ReasonRule::DoublePush => "double-push",
            ReasonRule::Threat => "threat",
            ReasonRule::Defend => "defend",
            ReasonRule::Quiet => "quiet",
        }
    }

    /// Look a rule up by name.
    pub fn from_name(name: &str) -> Option<ReasonRule> {
        ReasonRule::ALL.iter().copied().find(|r| r.name() == name)
    }
}

/// The detail vocabulary of the reason layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReasonDetail {
    /// A pawn.
    Pawn,
    /// A knight.
    Knight,
    /// A bishop.
    Bishop,
    /// A rook.
    Rook,
    /// A queen.
    Queen,
    /// A king.
    King,
    /// The centre of the board.
    Center,
    /// The king side of the board.
    KingSide,
    /// The queen side of the board.
    QueenSide,
    /// The back rank.
    BackRank,
    /// A material trade.
    Trade,
    /// The edge of the board.
    Edge,
}

impl ReasonDetail {
    /// Every detail, in index order.
    pub const ALL: [ReasonDetail; 12] = [
        ReasonDetail::Pawn,
        ReasonDetail::Knight,
        ReasonDetail::Bishop,
        ReasonDetail::Rook,
        ReasonDetail::Queen,
        ReasonDetail::King,
        ReasonDetail::Center,
        ReasonDetail::KingSide,
        ReasonDetail::QueenSide,
        ReasonDetail::BackRank,
        ReasonDetail::Trade,
        ReasonDetail::Edge,
    ];

    /// The detail word used in the reason grammar.
    pub const fn name(self) -> &'static str {
        match self {
            ReasonDetail::Pawn => "pawn",
            ReasonDetail::Knight => "knight",
            ReasonDetail::Bishop => "bishop",
            ReasonDetail::Rook => "rook",
            ReasonDetail::Queen => "queen",
            ReasonDetail::King => "king",
            ReasonDetail::Center => "center",
            ReasonDetail::KingSide => "king-side",
            ReasonDetail::QueenSide => "queen-side",
            ReasonDetail::BackRank => "back-rank",
            ReasonDetail::Trade => "trade",
            ReasonDetail::Edge => "edge",
        }
    }

    /// Look a detail up by name.
    pub fn from_name(name: &str) -> Option<ReasonDetail> {
        ReasonDetail::ALL.iter().copied().find(|d| d.name() == name)
    }
}

/// A parsed reason: side, ply, rule and optional detail.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReasonParts {
    /// Side that produced the reason (0 = White, 1 = Black).
    pub side: u8,
    /// Ply the move was played on.
    pub ply: u16,
    /// The rule that was picked.
    pub rule: ReasonRule,
    /// The detail of the rule, when the rule has one.
    pub detail: Option<ReasonDetail>,
}

impl ReasonParts {
    /// Render the reason in the grammar described at the module level.
    pub fn render(&self) -> String {
        let mut s = String::with_capacity(48);
        s.push_str(side_word(self.side));
        s.push_str(" p");
        s.push_str(&self.ply.to_string());
        s.push(' ');
        s.push_str(self.rule.name());
        if let Some(d) = self.detail {
            s.push(' ');
            s.push_str(d.name());
        }
        s
    }

    /// Parse a reason string; `None` when the text is outside the grammar.
    pub fn parse(text: &str) -> Option<ReasonParts> {
        let mut tokens = text.split_whitespace();
        let side_token = tokens.next()?;
        let ply_token = tokens.next()?;
        let rule_token = tokens.next()?;
        let detail_token = tokens.next();
        if tokens.next().is_some() {
            return None;
        }
        let side = match side_token {
            "white" => WHITE,
            "black" => BLACK,
            _ => return None,
        };
        let ply_text = ply_token.strip_prefix('p')?;
        let ply: u16 = ply_text.parse().ok()?;
        let rule = ReasonRule::from_name(rule_token)?;
        let detail = match detail_token {
            None => None,
            Some(t) => Some(ReasonDetail::from_name(t)?),
        };
        Some(ReasonParts {
            side,
            ply,
            rule,
            detail,
        })
    }
}

/// A rule candidate with its score.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RuleCandidate {
    /// The rule.
    pub rule: ReasonRule,
    /// The detail of the rule, when it has one.
    pub detail: Option<ReasonDetail>,
    /// The score read from the shared weight matrix.
    pub score: i64,
}

/// Collect the rules that apply to a move, with their shared-weight scores.
///
/// The scores come from the rule weights of `w`; no rule-specific constant
/// is baked into this function.
pub fn rule_candidates(
    w: &WeightMatrix,
    pos: &Position,
    mv: Move,
    f: &crate::features::FeatureVector,
) -> Vec<RuleCandidate> {
    let us = pos.side_to_move();
    let them = us ^ 1;
    let to = mv.to();
    let mut next = *pos;
    next.make_move(mv);
    let mut out = Vec::new();
    let push = |rule: ReasonRule, detail: Option<ReasonDetail>, out: &mut Vec<RuleCandidate>| {
        out.push(RuleCandidate {
            rule,
            detail,
            score: i64::from(w.rules[rule.index()]),
        });
    };

    if f.get(F_IS_CASTLE) == 1 {
        let detail = if file_of(to) >= 4 {
            ReasonDetail::KingSide
        } else {
            ReasonDetail::QueenSide
        };
        push(ReasonRule::Castle, Some(detail), &mut out);
    }
    if f.get(F_GIVES_CHECK) == 1 {
        push(ReasonRule::Check, Some(ReasonDetail::King), &mut out);
    }
    if f.get(crate::features::F_PROMO_KIND) > 0 {
        let kind = f.get(crate::features::F_PROMO_KIND) as u8;
        push(ReasonRule::Promote, Some(kind_detail(kind)), &mut out);
    }
    if f.get(crate::features::F_CAPTURED_KIND) > 0 {
        let kind = f.get(F_CAPTURED_KIND) as u8;
        push(ReasonRule::Capture, Some(kind_detail(kind)), &mut out);
    }
    if f.get(F_IS_EP) == 1 {
        push(ReasonRule::EnPassant, Some(ReasonDetail::Pawn), &mut out);
    }
    if f.get(F_IS_DOUBLE_PUSH) == 1 {
        push(ReasonRule::DoublePush, Some(ReasonDetail::Pawn), &mut out);
    }
    if f.get(F_DEVELOPED) == 1 {
        let kind = f.get(F_PIECE_KIND) as u8;
        push(ReasonRule::Develop, Some(kind_detail(kind)), &mut out);
    }
    if f.get(F_IS_CENTRAL) == 1 {
        push(ReasonRule::Centralize, Some(ReasonDetail::Center), &mut out);
    }

    // King safety: the king moved, or the number of enemy attackers on our
    // king went down.
    let before = count_attackers(pos, pos.king[us as usize], them);
    let after = f.get(F_OWN_KING_ATTACKERS);
    let king_moved = pos.piece_at(mv.from()) == chess_core::types::state_of(us, KING);
    if king_moved || after < before {
        let detail = if king_moved {
            if file_of(to) >= 4 {
                ReasonDetail::KingSide
            } else {
                ReasonDetail::QueenSide
            }
        } else {
            ReasonDetail::King
        };
        push(ReasonRule::KingSafety, Some(detail), &mut out);
    }

    // Enemy material that hangs: attacked by the moved piece and undefended.
    if let Some(detail) = hanging_enemy_detail(&next, to, us, them) {
        push(ReasonRule::HangingMaterial, Some(detail), &mut out);
    }

    // A fork: the moved piece attacks two or more enemy pieces.
    if forked_enemy_pieces(&next, to, them) >= 2 {
        push(ReasonRule::Threat, Some(ReasonDetail::Trade), &mut out);
    }

    // A defended friendly piece that the enemy attacks.
    if let Some(detail) = defended_friendly_detail(&next, to, us, them) {
        push(ReasonRule::Defend, Some(detail), &mut out);
    }

    push(ReasonRule::Quiet, None, &mut out);
    out
}

/// Pick the reason rule for a move.
///
/// The rules are scored with the shared weight matrix; ties are broken with
/// the side seed (`rng`), so the choice is deterministic but seed-sensitive.
pub fn explain(
    w: &WeightMatrix,
    pos: &Position,
    mv: Move,
    f: &crate::features::FeatureVector,
    ply: u16,
    side: u8,
    rng: &mut SplitMix64,
) -> ReasonParts {
    let candidates = rule_candidates(w, pos, mv, f);
    let mut best = candidates[0];
    let mut ties = 0usize;
    for c in candidates.iter() {
        if c.score > best.score {
            best = *c;
        }
    }
    for c in candidates.iter() {
        if c.score == best.score {
            ties += 1;
        }
    }
    if ties > 1 {
        let pick = rng.below(ties as u64) as usize;
        let mut seen = 0usize;
        for c in candidates.iter() {
            if c.score == best.score {
                if seen == pick {
                    best = *c;
                    break;
                }
                seen += 1;
            }
        }
    }
    ReasonParts {
        side,
        ply,
        rule: best.rule,
        detail: best.detail,
    }
}

fn kind_detail(kind: u8) -> ReasonDetail {
    match kind {
        1 => ReasonDetail::Pawn,
        2 => ReasonDetail::Knight,
        3 => ReasonDetail::Bishop,
        4 => ReasonDetail::Rook,
        5 => ReasonDetail::Queen,
        6 => ReasonDetail::King,
        _ => ReasonDetail::Trade,
    }
}

/// Detail of the first enemy piece attacked by our piece that has no defender.
fn hanging_enemy_detail(next: &Position, to: u8, us: u8, them: u8) -> Option<ReasonDetail> {
    let mut buf = [0u8; 32];
    let n = piece_attack_squares(next, to, &mut buf);
    let mut squares: Vec<u8> = buf[..n].to_vec();
    squares.sort_unstable();
    for sq in squares {
        let st = next.piece_at(sq);
        if st == 0 || chess_core::types::color_of_state(st) != them {
            continue;
        }
        if chess_core::types::kind_of_state(st) == KING {
            continue;
        }
        if count_attackers(next, sq, us) == 0 {
            return Some(kind_detail(chess_core::types::kind_of_state(st)));
        }
    }
    None
}

/// Number of enemy pieces attacked by our piece on `to`.
fn forked_enemy_pieces(next: &Position, to: u8, them: u8) -> i16 {
    let mut buf = [0u8; 32];
    let n = piece_attack_squares(next, to, &mut buf);
    let mut count = 0i16;
    for &sq in buf.iter().take(n) {
        let st = next.piece_at(sq);
        if st != 0 && chess_core::types::color_of_state(st) == them {
            count += 1;
        }
    }
    count
}

/// Detail of a friendly piece that our move defends while the enemy attacks it.
fn defended_friendly_detail(next: &Position, to: u8, us: u8, them: u8) -> Option<ReasonDetail> {
    let mut buf = [0u8; 32];
    let n = piece_attack_squares(next, to, &mut buf);
    let mut squares: Vec<u8> = buf[..n].to_vec();
    squares.sort_unstable();
    for sq in squares {
        let st = next.piece_at(sq);
        if st == 0 || chess_core::types::color_of_state(st) != us {
            continue;
        }
        if chess_core::types::kind_of_state(st) == KING {
            continue;
        }
        if count_attackers(next, sq, them) > 0 {
            return Some(kind_detail(chess_core::types::kind_of_state(st)));
        }
    }
    None
}

/// True when the square is one of the four central squares.
pub fn central(sq: u8) -> bool {
    is_central_square(sq)
}

/// True when the feature vector says the move gives check.
pub fn gives_check(f: &crate::features::FeatureVector) -> bool {
    f.get(F_GIVES_CHECK) == 1
}

/// True when the mover was in check before the move.
pub fn in_check_before(f: &crate::features::FeatureVector) -> bool {
    f.get(F_IN_CHECK_NOW) == 1
}

/// Number of our pieces attacking the enemy king after the move.
pub fn enemy_king_pressure(f: &crate::features::FeatureVector) -> i16 {
    f.get(F_ENEMY_KING_ATTACKERS)
}

#[cfg(test)]
mod tests {
    use super::{ReasonDetail, ReasonParts, ReasonRule, RULE_COUNT};
    use chess_core::types::BLACK;

    #[test]
    fn every_rule_has_a_unique_name() {
        let mut names: Vec<&str> = ReasonRule::ALL.iter().map(|r| r.name()).collect();
        names.sort_unstable();
        let before = names.len();
        names.dedup();
        assert_eq!(before, names.len());
        assert_eq!(ReasonRule::ALL.len(), RULE_COUNT);
        for (i, rule) in ReasonRule::ALL.iter().enumerate() {
            assert_eq!(rule.index(), i);
        }
    }

    #[test]
    fn render_and_parse_round_trip() {
        let parts = ReasonParts {
            side: BLACK,
            ply: 12,
            rule: ReasonRule::Capture,
            detail: Some(ReasonDetail::Pawn),
        };
        let text = parts.render();
        assert_eq!(text, "black p12 capture pawn");
        assert_eq!(ReasonParts::parse(&text), Some(parts));
    }

    #[test]
    fn parse_rejects_text_outside_the_grammar() {
        assert!(ReasonParts::parse("white p0 charge queen").is_none());
        assert!(ReasonParts::parse("purple p0 quiet").is_none());
        assert!(ReasonParts::parse("white x0 quiet").is_none());
        assert!(ReasonParts::parse("white p0 quiet extra bits here").is_none());
        assert!(ReasonParts::parse("").is_none());
    }

    #[test]
    fn a_reason_without_detail_parses() {
        let parts = ReasonParts {
            side: 0,
            ply: 3,
            rule: ReasonRule::Quiet,
            detail: None,
        };
        assert_eq!(parts.render(), "white p3 quiet");
        assert_eq!(ReasonParts::parse("white p3 quiet"), Some(parts));
    }
}
