//! Measure the game-time budget of the agent.

use std::time::Instant;

use tiny_chess_agent_core::{play_game, FeatureMode, GameConfig, WeightMatrix};
use tiny_chess_agent_host::Args;

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    let seed = args.get_u64("--seed").unwrap_or(1);
    let games = args.get_u64("--games").unwrap_or(20);
    let max_plies = args
        .get_u16("--plies")
        .unwrap_or(tiny_chess_agent_core::DEFAULT_MAX_PLIES);
    let mode = args
        .get("--mode")
        .and_then(FeatureMode::from_name)
        .unwrap_or(FeatureMode::Exact);

    let weights = WeightMatrix::hand_initialized();
    let mut plies = 0u64;
    let start = Instant::now();
    for g in 0..games {
        let cfg = GameConfig {
            seed: seed.wrapping_add(g),
            max_plies,
            mode,
        };
        let game = play_game(&weights, &cfg);
        plies += game.plies.len() as u64;
    }
    let elapsed = start.elapsed();
    let games_f = games as f64;
    println!("mode {}", mode.name());
    println!("games {}", games);
    println!("plies {}", plies);
    println!("total-ms {}", elapsed.as_millis());
    println!(
        "ms-per-game {:.3}",
        elapsed.as_secs_f64() * 1000.0 / games_f
    );
    println!(
        "plies-per-second {:.1}",
        plies as f64 / elapsed.as_secs_f64().max(1e-9)
    );
    println!("weights {}", weights.digest_hex());
}
