//! Feature view: board -> fixed-size integer feature vector.
//!
//! # Encoding (design)
//!
//! The board is the 64-square mailbox of `chess-core` (one byte per square,
//! state codes 0..=12). The agent reads it directly and produces, for one
//! candidate move, a **fixed-size vector of 32 `i16` values**
//! ([`FEATURE_LEN`]). The vector is the only thing the policy head consumes.
//!
//! # Quantization
//!
//! Every feature is an *exact small integer*: a count, a rank, a file, a
//! categorical flag or a bounded distance. No feature needs a fractional
//! representation, so **no Q-format scaling is applied** and no information is
//! lost by the quantization step. The decision path therefore contains no
//! `f32`, no `f64` and no fixed-point mantissa: weights are `i32`, features
//! are `i16`, and the dot product accumulates in `i64`.
//!
//! The alternative "Q32.32 everywhere" reading of the brief is therefore not
//! needed for the exact mode. It *is* provided in spirit by the ternary mode
//! (`crate::ternary`), which quantizes the feature vector to trits
//! `{-1, 0, +1}` and uses the de-04 `ternary-engine` packing.
//!
//! The board-level tensor view of `chess-core` (`TensorView`, 20 planes of
//! `i8`) is not used as the decision input; [`board_view_digest`] exposes its
//! FNV-1a digest so a dataset row can be tied to the chess-plato tensor view
//! without paying for the conversion on every candidate move.
//!
//! # Feature list
//!
//! | index | name | meaning | range |
//!|-------|------|---------|-------|
//! | 0 | piece kind | kind of the moving piece (P..K) | 1..=6 |
//! | 1 | from file | file of the origin square | 0..=7 |
//! | 2 | from rank | rank index of the origin square | 0..=7 |
//! | 3 | to file | file of the destination square | 0..=7 |
//! | 4 | to rank | rank index of the destination square | 0..=7 |
//! | 5 | to centre distance | half-step distance from the board centre | 0..=7 |
//! | 6 | is capture | the move captures a piece | 0/1 |
//! | 7 | captured kind | kind of the captured piece | 0..=6 |
//! | 8 | promo kind | kind produced by a promotion | 0..=5 |
//! | 9 | gives check | the opponent is in check afterwards | 0/1 |
//! | 10 | in check now | the mover is in check before the move | 0/1 |
//! | 11 | double push | the move is a double pawn push | 0/1 |
//! | 12 | castle | the move is castling | 0/1 |
//! | 13 | en passant | the move is an en-passant capture | 0/1 |
//! | 14 | mobility | free destinations of the moved piece | 0..=27 |
//! | 15 | defenders | own pieces attacking the destination | 0..=8 |
//! | 16 | attackers | enemy pieces attacking the destination | 0..=8 |
//! | 17 | own king attackers | enemy pieces attacking our king | 0..=8 |
//! | 18 | enemy king attackers | own pieces attacking the enemy king | 0..=8 |
//! | 19 | capture undefended | the captured piece was undefended | 0/1 |
//! | 20 | developed | a knight or bishop left the home rank | 0/1 |
//! | 21 | pawn advance | pawn rank progress in the mover's direction | 0..=7 |
//! | 22 | is central | destination is d4/e4/d5/e5 | 0/1 |
//! | 23 | castle rights | castling rights the mover still holds | 0..=4 |
//! | 24 | side | side to move (0 = White, 1 = Black) | 0/1 |
//! | 25 | ply | ply index, clamped | 0..=255 |
//! | 26 | ep available | an en-passant target exists | 0/1 |
//! | 27 | on edge | destination is on the a- or h-file | 0/1 |
//! | 28 | from home row | origin is on the mover's home rank | 0/1 |
//! | 29 | our pieces | count of the mover's pieces | 0..=16 |
//! | 30 | enemy pieces | count of the opponent's pieces | 0..=16 |
//! | 31 | piece count delta | our pieces minus enemy pieces | -16..=16 |

use chess_core::types::{
    color_of_state, file_of, kind_of_state, rank_of, square, BISHOP, BLACK, EMPTY, KING, KNIGHT,
    NO_SQUARE, PAWN, QUEEN, ROOK, WHITE,
};
use chess_core::{Move, Position, TensorView};

/// Number of features in one feature vector.
pub const FEATURE_LEN: usize = 32;

pub const F_PIECE_KIND: usize = 0;
pub const F_FROM_FILE: usize = 1;
pub const F_FROM_RANK: usize = 2;
pub const F_TO_FILE: usize = 3;
pub const F_TO_RANK: usize = 4;
pub const F_TO_CENTER_DIST: usize = 5;
pub const F_IS_CAPTURE: usize = 6;
pub const F_CAPTURED_KIND: usize = 7;
pub const F_PROMO_KIND: usize = 8;
pub const F_GIVES_CHECK: usize = 9;
pub const F_IN_CHECK_NOW: usize = 10;
pub const F_IS_DOUBLE_PUSH: usize = 11;
pub const F_IS_CASTLE: usize = 12;
pub const F_IS_EP: usize = 13;
pub const F_PIECE_MOBILITY: usize = 14;
pub const F_DEFENDERS: usize = 15;
pub const F_ATTACKERS: usize = 16;
pub const F_OWN_KING_ATTACKERS: usize = 17;
pub const F_ENEMY_KING_ATTACKERS: usize = 18;
pub const F_CAPTURE_UNDEFENDED: usize = 19;
pub const F_DEVELOPED: usize = 20;
pub const F_PAWN_ADVANCE: usize = 21;
pub const F_IS_CENTRAL: usize = 22;
pub const F_CASTLE_RIGHTS: usize = 23;
pub const F_SIDE: usize = 24;
pub const F_PLY: usize = 25;
pub const F_EP_AVAILABLE: usize = 26;
pub const F_ON_EDGE: usize = 27;
pub const F_FROM_HOME_ROW: usize = 28;
pub const F_OUR_PIECES: usize = 29;
pub const F_ENEMY_PIECES: usize = 30;
pub const F_PIECE_COUNT_DELTA: usize = 31;

/// Names of the feature slots, in index order.
pub const FEATURE_NAMES: [&str; FEATURE_LEN] = [
    "piece_kind",
    "from_file",
    "from_rank",
    "to_file",
    "to_rank",
    "to_center_dist",
    "is_capture",
    "captured_kind",
    "promo_kind",
    "gives_check",
    "in_check_now",
    "is_double_push",
    "is_castle",
    "is_ep",
    "mobility",
    "defenders",
    "attackers",
    "own_king_attackers",
    "enemy_king_attackers",
    "capture_undefended",
    "developed",
    "pawn_advance",
    "is_central",
    "castle_rights",
    "side",
    "ply",
    "ep_available",
    "on_edge",
    "from_home_row",
    "our_pieces",
    "enemy_pieces",
    "piece_count_delta",
];

/// A fixed-size feature vector: 32 `i16` values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FeatureVector {
    /// The feature values, indexed by the `F_*` constants.
    pub v: [i16; FEATURE_LEN],
}

impl FeatureVector {
    /// All-zero feature vector.
    pub const fn zero() -> Self {
        FeatureVector {
            v: [0; FEATURE_LEN],
        }
    }

    /// The value of one feature slot.
    pub fn get(&self, index: usize) -> i16 {
        self.v[index]
    }

    /// Set one feature slot.
    pub fn set(&mut self, index: usize, value: i16) {
        self.v[index] = value;
    }
}

impl Default for FeatureVector {
    fn default() -> Self {
        FeatureVector::zero()
    }
}

/// Knight offsets.
const KNIGHT_STEPS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

/// King offsets.
const KING_STEPS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

/// Rook directions.
const ROOK_DIRS: [(i8, i8); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];

/// Bishop directions.
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// Queen directions.
const QUEEN_DIRS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

fn on_board(file: i32, rank: i32) -> bool {
    (0..8).contains(&file) && (0..8).contains(&rank)
}

fn sq_of(file: i32, rank: i32) -> u8 {
    square(file as u8, rank as u8)
}

/// True when the piece standing on `from` attacks the square `to`.
///
/// This is an independent, self-contained attack test: the agent needs attack
/// *counts* (defenders, attackers), which `chess-core` does not expose.
pub fn attacks_from(pos: &Position, from: u8, to: u8) -> bool {
    let st = pos.piece_at(from);
    if st == EMPTY || from == to {
        return false;
    }
    let kind = kind_of_state(st);
    let color = color_of_state(st);
    let df = i32::from(file_of(to)) - i32::from(file_of(from));
    let dr = i32::from(rank_of(to)) - i32::from(rank_of(from));
    match kind {
        PAWN => {
            let dir = if color == WHITE { 1 } else { -1 };
            dr == dir && df.abs() == 1
        }
        KNIGHT => df.abs() + dr.abs() == 3,
        KING => df.abs() <= 1 && dr.abs() <= 1,
        BISHOP => df.abs() == dr.abs() && df != 0 && ray_clear(pos, from, to),
        ROOK => (df == 0 || dr == 0) && ray_clear(pos, from, to),
        QUEEN => (df == 0 || dr == 0 || df.abs() == dr.abs()) && ray_clear(pos, from, to),
        _ => false,
    }
}

/// True when no piece stands strictly between `from` and `to` on their ray.
fn ray_clear(pos: &Position, from: u8, to: u8) -> bool {
    let df = i32::from(file_of(to)) - i32::from(file_of(from));
    let dr = i32::from(rank_of(to)) - i32::from(rank_of(from));
    let step_f = df.signum();
    let step_r = dr.signum();
    let mut file = i32::from(file_of(from)) + step_f;
    let mut rank = i32::from(rank_of(from)) + step_r;
    loop {
        if file == i32::from(file_of(to)) && rank == i32::from(rank_of(to)) {
            return true;
        }
        if !on_board(file, rank) {
            return false;
        }
        if pos.piece_at(sq_of(file, rank)) != EMPTY {
            return false;
        }
        file += step_f;
        rank += step_r;
    }
}

/// Number of pieces of colour `by` that attack `sq`.
pub fn count_attackers(pos: &Position, sq: u8, by: u8) -> i16 {
    let mut n = 0i16;
    for from in 0..64u8 {
        let st = pos.piece_at(from);
        if st != EMPTY && color_of_state(st) == by && attacks_from(pos, from, sq) {
            n += 1;
        }
    }
    n
}

/// Squares attacked by the piece on `from`; returns how many were written.
pub fn piece_attack_squares(pos: &Position, from: u8, out: &mut [u8; 32]) -> usize {
    let st = pos.piece_at(from);
    if st == EMPTY {
        return 0;
    }
    let kind = kind_of_state(st);
    let color = color_of_state(st);
    let f = i32::from(file_of(from));
    let r = i32::from(rank_of(from));
    let mut n = 0usize;
    let mut push = |file: i32, rank: i32, n: &mut usize| {
        if on_board(file, rank) && *n < out.len() {
            out[*n] = sq_of(file, rank);
            *n += 1;
        }
    };
    match kind {
        PAWN => {
            let dr = if color == WHITE { 1 } else { -1 };
            push(f - 1, r + dr, &mut n);
            push(f + 1, r + dr, &mut n);
        }
        KNIGHT => {
            for &(df, dr) in KNIGHT_STEPS.iter() {
                push(f + i32::from(df), r + i32::from(dr), &mut n);
            }
        }
        KING => {
            for &(df, dr) in KING_STEPS.iter() {
                push(f + i32::from(df), r + i32::from(dr), &mut n);
            }
        }
        BISHOP | ROOK | QUEEN => {
            let dirs: &[(i8, i8)] = match kind {
                BISHOP => &BISHOP_DIRS,
                ROOK => &ROOK_DIRS,
                _ => &QUEEN_DIRS,
            };
            for &(df, dr) in dirs.iter() {
                let step_f = i32::from(df);
                let step_r = i32::from(dr);
                let mut file = f + step_f;
                let mut rank = r + step_r;
                while on_board(file, rank) {
                    push(file, rank, &mut n);
                    if pos.piece_at(sq_of(file, rank)) != EMPTY {
                        break;
                    }
                    file += step_f;
                    rank += step_r;
                }
            }
        }
        _ => {}
    }
    n
}

/// Home rank index for a colour.
pub fn home_rank(side: u8) -> u8 {
    if side == WHITE {
        0
    } else {
        7
    }
}

/// The FNV-1a digest of the `chess-core` tensor view of `pos`.
///
/// Provided so a dataset row can be tied to the chess-plato tensor view
/// (20 planes of `i8`) without materialising it per candidate move.
pub fn board_view_digest(pos: &Position) -> u64 {
    TensorView::from_position(pos).digest()
}

/// Build the feature vector of one candidate move.
///
/// The position is **not** modified: the move is applied to a copy so that
/// "after the move" features (mobility, defenders, attackers, checks) are
/// measured on the resulting board.
pub fn features_for_move(pos: &Position, mv: Move, ply: u16) -> FeatureVector {
    let us = pos.side_to_move();
    let them = us ^ 1;
    let from = mv.from();
    let to = mv.to();
    let kind = kind_of_state(pos.piece_at(from));
    let mut next = *pos;
    next.make_move(mv);

    let mut f = FeatureVector::zero();
    let to_file = file_of(to);
    let to_rank = rank_of(to);
    let df = (2 * i32::from(to_file) - 7).abs();
    let dr = (2 * i32::from(to_rank) - 7).abs();

    f.set(F_PIECE_KIND, kind as i16);
    f.set(F_FROM_FILE, i16::from(file_of(from)));
    f.set(F_FROM_RANK, i16::from(rank_of(from)));
    f.set(F_TO_FILE, i16::from(to_file));
    f.set(F_TO_RANK, i16::from(to_rank));
    f.set(F_TO_CENTER_DIST, ((df + dr) / 2) as i16);
    f.set(F_SIDE, i16::from(us));
    f.set(F_PLY, i16::from(ply.min(255) as u8));

    let is_capture = pos.is_capture(mv);
    f.set(F_IS_CAPTURE, i16::from(is_capture));
    if is_capture {
        let target = pos.piece_at(to);
        let captured = if target == EMPTY {
            PAWN
        } else {
            kind_of_state(target)
        };
        f.set(F_CAPTURED_KIND, i16::from(captured));
    }
    if mv.is_promotion() {
        f.set(F_PROMO_KIND, i16::from(mv.promo_kind()));
    }

    f.set(F_GIVES_CHECK, i16::from(next.in_check()));
    f.set(F_IN_CHECK_NOW, i16::from(pos.in_check()));
    f.set(F_IS_DOUBLE_PUSH, i16::from(mv.is_double_push()));
    f.set(F_IS_CASTLE, i16::from(pos.is_castling(mv)));
    f.set(F_IS_EP, i16::from(pos.is_en_passant(mv)));

    // Mobility: free destinations of the moved piece on the resulting board.
    let mut buf = [0u8; 32];
    let n = piece_attack_squares(&next, to, &mut buf);
    let mut mobility = 0i16;
    for &sq in buf.iter().take(n) {
        let st = next.piece_at(sq);
        if st == EMPTY || color_of_state(st) != us {
            mobility += 1;
        }
    }
    f.set(F_PIECE_MOBILITY, mobility);

    f.set(F_DEFENDERS, count_attackers(&next, to, us));
    f.set(F_ATTACKERS, count_attackers(&next, to, them));
    let own_king = next.king[us as usize];
    let enemy_king = next.king[them as usize];
    f.set(F_OWN_KING_ATTACKERS, count_attackers(&next, own_king, them));
    f.set(
        F_ENEMY_KING_ATTACKERS,
        count_attackers(&next, enemy_king, us),
    );

    if is_capture {
        f.set(
            F_CAPTURE_UNDEFENDED,
            i16::from(count_attackers(&next, to, them) == 0),
        );
    }

    let developed = (kind == KNIGHT || kind == BISHOP) && rank_of(from) == home_rank(us);
    f.set(F_DEVELOPED, i16::from(developed));

    if kind == PAWN {
        let advance = if us == WHITE {
            i16::from(rank_of(to))
        } else {
            i16::from(7 - rank_of(to))
        };
        f.set(F_PAWN_ADVANCE, advance);
    }

    let central = (to_file == 3 || to_file == 4) && (to_rank == 3 || to_rank == 4);
    f.set(F_IS_CENTRAL, i16::from(central));

    let rights = if us == WHITE {
        (pos.castling & 0b0011).count_ones()
    } else {
        (pos.castling & 0b1100).count_ones()
    };
    f.set(F_CASTLE_RIGHTS, rights as i16);

    f.set(F_EP_AVAILABLE, i16::from(pos.ep != NO_SQUARE));
    f.set(F_ON_EDGE, i16::from(to_file == 0 || to_file == 7));
    f.set(F_FROM_HOME_ROW, i16::from(rank_of(from) == home_rank(us)));

    let mut ours = 0i16;
    let mut theirs = 0i16;
    for &st in next.board.iter() {
        if st == EMPTY {
            continue;
        }
        if color_of_state(st) == us {
            ours += 1;
        } else {
            theirs += 1;
        }
    }
    f.set(F_OUR_PIECES, ours);
    f.set(F_ENEMY_PIECES, theirs);
    f.set(F_PIECE_COUNT_DELTA, ours - theirs);
    f
}

/// The feature vector of the position itself (no candidate move).
///
/// Used by the reason layer to describe the board the move was made from.
pub fn position_features(pos: &Position) -> FeatureVector {
    let mut f = FeatureVector::zero();
    let mut ours = 0i16;
    let mut theirs = 0i16;
    for &st in pos.board.iter() {
        if st == EMPTY {
            continue;
        }
        if color_of_state(st) == pos.side_to_move() {
            ours += 1;
        } else {
            theirs += 1;
        }
    }
    f.set(F_OUR_PIECES, ours);
    f.set(F_ENEMY_PIECES, theirs);
    f.set(F_PIECE_COUNT_DELTA, ours - theirs);
    f.set(F_SIDE, i16::from(pos.side_to_move()));
    f.set(F_EP_AVAILABLE, i16::from(pos.ep != NO_SQUARE));
    f
}

/// Kind name of a piece kind, for reason details.
pub fn kind_name(kind: u8) -> &'static str {
    match kind {
        PAWN => "pawn",
        KNIGHT => "knight",
        BISHOP => "bishop",
        ROOK => "rook",
        QUEEN => "queen",
        KING => "king",
        _ => "piece",
    }
}

/// True when the square is one of the four central squares.
pub fn is_central_square(sq: u8) -> bool {
    let f = file_of(sq);
    let r = rank_of(sq);
    (f == 3 || f == 4) && (r == 3 || r == 4)
}

/// The colour of a side byte used by the agent (`0` White, `1` Black).
pub const fn side_word(side: u8) -> &'static str {
    if side == BLACK {
        "black"
    } else {
        "white"
    }
}

#[cfg(test)]
mod tests {
    use super::{
        attacks_from, count_attackers, features_for_move, piece_attack_squares, FEATURE_LEN,
        FEATURE_NAMES,
    };
    use chess_core::types::{EMPTY, PAWN, ROOK, WHITE};
    use chess_core::{Move, Position};

    #[test]
    fn feature_vector_is_fixed_size() {
        let pos = Position::startpos();
        let mv = Move::double_push(12, 28);
        let f = features_for_move(&pos, mv, 0);
        assert_eq!(f.v.len(), FEATURE_LEN);
        assert_eq!(FEATURE_NAMES.len(), FEATURE_LEN);
    }

    #[test]
    fn opening_double_push_is_seen() {
        let pos = Position::startpos();
        let mv = Move::double_push(12, 28);
        let f = features_for_move(&pos, mv, 0);
        assert_eq!(f.get(0), PAWN as i16);
        assert_eq!(f.get(11), 1); // double push
        assert_eq!(f.get(6), 0); // no capture
        assert_eq!(f.get(24), WHITE as i16);
    }

    #[test]
    fn capture_is_seen() {
        let pos = Position::from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
        let mv = Move::capture(28, 35);
        let f = features_for_move(&pos, mv, 0);
        assert_eq!(f.get(6), 1);
        assert_eq!(f.get(7), PAWN as i16);
    }

    #[test]
    fn attackers_are_counted() {
        let pos = Position::from_fen("4k3/8/8/8/4n3/8/4R3/4K3 w - - 0 1").unwrap();
        // The white rook on e2 (square 12) attacks e4 (square 28), where the
        // black knight stands.
        assert!(attacks_from(&pos, 12, 28));
        let n = count_attackers(&pos, 28, WHITE);
        assert!(n >= 1);
    }

    #[test]
    fn attack_squares_of_a_rook() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1").unwrap();
        let mut buf = [0u8; 32];
        let n = piece_attack_squares(&pos, 12, &mut buf);
        assert!(n >= 7);
        assert!(buf[..n].contains(&20)); // e3
    }

    #[test]
    fn empty_square_has_no_attacks() {
        let pos = Position::startpos();
        let mut buf = [0u8; 32];
        assert_eq!(piece_attack_squares(&pos, 27, &mut buf), 0);
        assert_eq!(pos.piece_at(0), ROOK); // a1 holds a white rook
        assert_eq!(pos.piece_at(27), EMPTY); // d4 is empty
    }
}
