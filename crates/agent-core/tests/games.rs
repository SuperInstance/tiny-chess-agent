//! The game runner: legality, termination and the seed census.

use chess_core::{Move, Position, Status};
use tiny_chess_agent_core::{play_game, FeatureMode, GameConfig, Termination, WeightMatrix};

/// Replay a game from the start and check every ply against `chess-core`.
fn replay_is_legal(game: &tiny_chess_agent_core::GameResult) {
    let mut pos = Position::startpos();
    for p in &game.plies {
        assert!(pos.is_legal(p.mv), "illegal move at ply {}", p.ply);
        assert_eq!(pos.side_to_move(), p.side);
        pos.make_move(p.mv);
    }
    assert_eq!(pos.to_string(), game.final_fen);
}

#[test]
fn twenty_seeded_games_play_out_legally() {
    let w = WeightMatrix::hand_initialized();
    let mut terminations = Vec::new();
    for seed in 1..=20u64 {
        let g = play_game(
            &w,
            &GameConfig {
                seed,
                ..GameConfig::default()
            },
        );
        assert!(!g.plies.is_empty(), "seed {} produced no plies", seed);
        replay_is_legal(&g);
        assert!(g.plies.len() <= 200);
        terminations.push(g.termination);
    }
    // The census must not be degenerate: at least two different endings.
    let mut unique: Vec<&str> = terminations.iter().map(|t| t.name()).collect();
    unique.sort_unstable();
    unique.dedup();
    assert!(
        unique.len() >= 2,
        "all games ended the same way: {:?}",
        unique
    );
}

#[test]
fn twenty_seeded_games_play_out_legally_in_the_ternary_mode() {
    let w = WeightMatrix::hand_initialized();
    for seed in 1..=20u64 {
        let g = play_game(
            &w,
            &GameConfig {
                seed,
                mode: FeatureMode::Ternary,
                ..GameConfig::default()
            },
        );
        assert!(!g.plies.is_empty());
        replay_is_legal(&g);
    }
}

#[test]
fn every_game_ends_with_a_legal_terminal_position() {
    let w = WeightMatrix::hand_initialized();
    for seed in 1..=12u64 {
        let g = play_game(
            &w,
            &GameConfig {
                seed,
                ..GameConfig::default()
            },
        );
        let pos = Position::from_fen(&g.final_fen).expect("final fen parses");
        match g.termination {
            Termination::Checkmate => {
                assert_eq!(pos.status(), Status::Checkmate);
                assert!(g.result == "1-0" || g.result == "0-1");
            }
            Termination::Stalemate => {
                assert_eq!(pos.status(), Status::Stalemate);
                assert_eq!(g.result, "1/2-1/2");
            }
            Termination::FiftyMove => {
                assert!(pos.is_fifty_move_draw());
                assert_eq!(g.result, "*");
            }
            Termination::MoveCap => {
                assert_eq!(g.plies.len(), 200);
                assert_eq!(g.result, "*");
            }
        }
    }
}

#[test]
fn the_two_sides_of_a_game_use_the_same_weights() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    assert_eq!(g.weight_digest, w.digest());
    let mut sides = Vec::new();
    for p in &g.plies {
        sides.push(p.side);
    }
    assert!(
        sides.contains(&0) && sides.contains(&1),
        "both sides must move"
    );
}

#[test]
fn the_chosen_move_is_always_in_the_legal_list() {
    let w = WeightMatrix::hand_initialized();
    for seed in 1..=6u64 {
        let g = play_game(
            &w,
            &GameConfig {
                seed,
                ..GameConfig::default()
            },
        );
        for p in &g.plies {
            assert!(p.legal.contains(&p.mv), "chosen move not in the legal list");
            assert_eq!(p.legal.len(), p.scores.len());
            let chosen_index = p.legal.iter().position(|&m| m == p.mv).unwrap();
            assert_eq!(p.scores[chosen_index], p.score);
        }
    }
}

#[test]
fn a_game_reaches_a_move_cap_when_it_is_set_low() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(
        &w,
        &GameConfig {
            seed: 4,
            max_plies: 12,
            ..GameConfig::default()
        },
    );
    assert_eq!(g.plies.len(), 12);
    let last: &Move = &g.plies[11].mv;
    assert!(last.bits() > 0);
}
