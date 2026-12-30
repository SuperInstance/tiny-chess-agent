//! Play one deterministic game and print it.

use tiny_chess_agent_core::{play_game, FeatureMode, GameConfig, WeightMatrix};
use tiny_chess_agent_host::{print_game, Args};

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    let seed = args.get_u64("--seed").unwrap_or(1);
    let max_plies = args
        .get_u16("--plies")
        .unwrap_or(tiny_chess_agent_core::DEFAULT_MAX_PLIES);
    let mode = args
        .get("--mode")
        .and_then(FeatureMode::from_name)
        .unwrap_or(FeatureMode::Exact);
    let weights = WeightMatrix::hand_initialized();
    let cfg = GameConfig {
        seed,
        max_plies,
        mode,
    };
    let game = play_game(&weights, &cfg);
    print_game(&game);
}
