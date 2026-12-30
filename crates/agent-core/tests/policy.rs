//! The policy head: legal-move coverage and deterministic selection.

use chess_core::Position;
use tiny_chess_agent_core::policy::{quantize, score_moves, SCORE_QUANTUM};
use tiny_chess_agent_core::{choose_move, FeatureMode, SplitMix64, WeightMatrix};

#[test]
fn every_scored_move_is_legal() {
    let w = WeightMatrix::hand_initialized();
    let pos = Position::startpos();
    let scored = score_moves(&w, &pos, 0, FeatureMode::Exact);
    assert_eq!(scored.len(), pos.legal_moves().len());
    for m in &scored {
        assert!(pos.is_legal(m.mv));
    }
}

#[test]
fn the_choice_is_reproducible_for_a_seed() {
    let w = WeightMatrix::hand_initialized();
    let pos = Position::startpos();
    let scored = score_moves(&w, &pos, 0, FeatureMode::Exact);
    let mut a = SplitMix64::new(99);
    let mut b = SplitMix64::new(99);
    assert_eq!(choose_move(&scored, &mut a), choose_move(&scored, &mut b));
}

#[test]
fn the_quantum_groups_near_equal_scores() {
    assert_eq!(quantize(0), 0);
    assert_eq!(quantize(SCORE_QUANTUM - 1), 0);
    assert_eq!(quantize(SCORE_QUANTUM), 1);
    assert_eq!(quantize(-1), -1);
    assert_eq!(quantize(-SCORE_QUANTUM), -1);
}

#[test]
fn the_weights_drive_the_decision() {
    let w = WeightMatrix::hand_initialized();
    let pos = Position::startpos();
    let scored = score_moves(&w, &pos, 0, FeatureMode::Exact);
    let mut tweaked = w.clone();
    // Make central squares worthless: the choice must change.
    tweaked.linear[tiny_chess_agent_core::features::F_TO_CENTER_DIST] = 500;
    let scored2 = score_moves(&tweaked, &pos, 0, FeatureMode::Exact);
    assert_ne!(scored[0].score, scored2[0].score);
}

#[test]
fn the_ternary_mode_is_available_and_different() {
    let w = WeightMatrix::hand_initialized();
    let pos = Position::startpos();
    let exact = score_moves(&w, &pos, 0, FeatureMode::Exact);
    let ternary = score_moves(&w, &pos, 0, FeatureMode::Ternary);
    assert_eq!(exact.len(), ternary.len());
    assert!(exact
        .iter()
        .zip(ternary.iter())
        .any(|(a, b)| a.score != b.score));
}

#[test]
fn the_ternary_mode_uses_the_same_weights() {
    let w = WeightMatrix::hand_initialized();
    let pos = Position::startpos();
    let base = score_moves(&w, &pos, 0, FeatureMode::Ternary);
    let mut tweaked = w.clone();
    tweaked.linear[tiny_chess_agent_core::features::F_TO_CENTER_DIST] = 900;
    let other = score_moves(&tweaked, &pos, 0, FeatureMode::Ternary);
    assert_ne!(base[0].score, other[0].score);
}
