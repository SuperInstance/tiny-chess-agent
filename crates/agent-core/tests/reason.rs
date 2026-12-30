//! The reason layer: grammar, vocabulary and shared-weight selection.

use tiny_chess_agent_core::reason::{ReasonParts, ReasonRule};
use tiny_chess_agent_core::{play_game, GameConfig, SplitMix64, WeightMatrix};

fn games(seed_base: u64, count: u64) -> Vec<tiny_chess_agent_core::GameResult> {
    let w = WeightMatrix::hand_initialized();
    (0..count)
        .map(|i| {
            play_game(
                &w,
                &GameConfig {
                    seed: seed_base + i,
                    ..GameConfig::default()
                },
            )
        })
        .collect()
}

#[test]
fn every_reason_of_twenty_games_is_inside_the_grammar() {
    let all = games(1, 20);
    let mut checked = 0usize;
    for g in &all {
        for p in &g.plies {
            let parts = ReasonParts::parse(&p.reason).expect("reason parses");
            assert_eq!(parts.side, p.side);
            assert_eq!(parts.ply, p.ply);
            assert_eq!(parts.rule, p.rule);
            assert!(ReasonRule::from_name(parts.rule.name()).is_some());
            checked += 1;
        }
    }
    assert!(checked > 1000, "expected many reasons, got {}", checked);
}

#[test]
fn every_reason_of_the_ternary_mode_is_inside_the_grammar() {
    let w = WeightMatrix::hand_initialized();
    for seed in 0..8u64 {
        let g = play_game(
            &w,
            &GameConfig {
                seed,
                mode: tiny_chess_agent_core::FeatureMode::Ternary,
                ..GameConfig::default()
            },
        );
        for p in &g.plies {
            assert!(ReasonParts::parse(&p.reason).is_some(), "{}", p.reason);
        }
    }
}

#[test]
fn the_reason_uses_only_the_closed_vocabulary() {
    for g in games(1, 6) {
        for p in &g.plies {
            let parts = ReasonParts::parse(&p.reason).unwrap();
            let words: Vec<&str> = p.reason.split_whitespace().collect();
            assert!(words.len() >= 3 && words.len() <= 4);
            assert!(ReasonRule::from_name(words[2]).is_some());
            if let Some(detail) = parts.detail {
                assert_eq!(detail.name(), words[3]);
            }
        }
    }
}

#[test]
fn the_reason_weights_are_shared_with_the_policy() {
    // The rule weights live in the same matrix as the move weights: changing a
    // rule weight changes the reason, and the matrix digest changes with it.
    let mut w = WeightMatrix::hand_initialized();
    let base_digest = w.digest();
    w.rules[ReasonRule::Quiet as usize] = 1000;
    assert_ne!(w.digest(), base_digest);
    let pos = chess_core::Position::startpos();
    let scored =
        tiny_chess_agent_core::score_moves(&w, &pos, 0, tiny_chess_agent_core::FeatureMode::Exact);
    let mut rng = SplitMix64::new(1);
    let parts =
        tiny_chess_agent_core::explain(&w, &pos, scored[0].mv, &scored[0].features, 0, 0, &mut rng);
    assert_eq!(parts.rule, ReasonRule::Quiet);
}

#[test]
fn the_reason_carries_the_side_and_the_ply() {
    let all = games(5, 3);
    for g in &all {
        for p in &g.plies {
            let parts = ReasonParts::parse(&p.reason).unwrap();
            assert_eq!(parts.side, p.side);
            assert_eq!(parts.ply, p.ply);
            let side_word = if p.side == 0 { "white" } else { "black" };
            assert!(p.reason.starts_with(side_word));
        }
    }
}
