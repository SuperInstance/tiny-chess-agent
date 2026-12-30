//! Determinism: the same weights and seeds always give the same game.

use tiny_chess_agent_core::{play_game, FeatureMode, GameConfig, WeightMatrix};

/// Golden transcript digests. They are pinned so that the debug and the
/// release build are checked against the same values: a difference between the
/// two builds fails one of the two test runs.
const EXACT_SEED_1: &str = "06d3a38aae89429238e1070a8a5d700c5bfac6fc278b446bb67dbddae750d21a";
const EXACT_SEED_7: &str = "7f0f263d13292947a8b1b45ac4dfcacb301e102eda9e75bcfa2a0a86919a7ca6";
const EXACT_SEED_42: &str = "4edfc8c4b19794e262a210534c81c5a6dd6a5a116be4a94557edacaac463f1fd";
const TERNARY_SEED_1: &str = "c446488a29bbdc27687683d934c72d2047d6ea260789b38fd56d5f8312a76791";

fn transcript(seed: u64, mode: FeatureMode) -> String {
    let w = WeightMatrix::hand_initialized();
    play_game(
        &w,
        &GameConfig {
            seed,
            mode,
            ..GameConfig::default()
        },
    )
    .transcript
    .to_hex()
}

#[test]
fn two_runs_with_the_same_seed_give_the_same_transcript() {
    for seed in [1u64, 7, 42] {
        assert_eq!(
            transcript(seed, FeatureMode::Exact),
            transcript(seed, FeatureMode::Exact)
        );
    }
}

#[test]
fn the_transcript_digests_are_pinned() {
    assert_eq!(transcript(1, FeatureMode::Exact), EXACT_SEED_1);
    assert_eq!(transcript(7, FeatureMode::Exact), EXACT_SEED_7);
    assert_eq!(transcript(42, FeatureMode::Exact), EXACT_SEED_42);
    assert_eq!(transcript(1, FeatureMode::Ternary), TERNARY_SEED_1);
}

#[test]
fn different_seeds_give_different_transcripts() {
    assert_ne!(
        transcript(1, FeatureMode::Exact),
        transcript(7, FeatureMode::Exact)
    );
}

#[test]
fn the_modes_give_different_transcripts() {
    assert_ne!(
        transcript(1, FeatureMode::Exact),
        transcript(1, FeatureMode::Ternary)
    );
}

#[test]
fn the_moves_of_two_runs_are_identical() {
    let w = WeightMatrix::hand_initialized();
    let a = play_game(&w, &GameConfig::default());
    let b = play_game(&w, &GameConfig::default());
    assert_eq!(a.plies.len(), b.plies.len());
    for (x, y) in a.plies.iter().zip(b.plies.iter()) {
        assert_eq!(x.mv, y.mv);
        assert_eq!(x.token, y.token);
        assert_eq!(x.reason, y.reason);
        assert_eq!(x.commitment, y.commitment);
    }
}

#[test]
fn the_weight_digest_is_pinned() {
    let w = WeightMatrix::hand_initialized();
    assert_eq!(
        w.digest_hex(),
        "c47ffc66520c2b3857c52b3556e126f656b3400ae84be046a74e7c122a2720e8"
    );
}
