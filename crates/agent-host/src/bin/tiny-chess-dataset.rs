//! Play seeded games and write the dataset as JSONL.

use std::fs::File;
use std::io::{BufWriter, Write};

use tiny_chess_agent_core::{
    play_game, rows_from_game, write_jsonl, FeatureMode, GameConfig, WeightMatrix,
};
use tiny_chess_agent_host::Args;

fn main() {
    let args = Args::parse(std::env::args().skip(1));
    let seed = args.get_u64("--seed").unwrap_or(1);
    let games = args.get_u64("--games").unwrap_or(1);
    let max_plies = args
        .get_u16("--plies")
        .unwrap_or(tiny_chess_agent_core::DEFAULT_MAX_PLIES);
    let mode = args
        .get("--mode")
        .and_then(FeatureMode::from_name)
        .unwrap_or(FeatureMode::Exact);
    let out_path = args.get("--out").unwrap_or("dataset.jsonl");

    let weights = WeightMatrix::hand_initialized();
    let file = File::create(out_path).expect("create output file");
    let mut out = BufWriter::new(file);
    let mut rows = 0u64;
    for g in 0..games {
        let cfg = GameConfig {
            seed: seed.wrapping_add(g),
            max_plies,
            mode,
        };
        let game = play_game(&weights, &cfg);
        let game_rows = rows_from_game(&game);
        rows += game_rows.len() as u64;
        write_jsonl(&mut out, &game_rows).expect("write rows");
    }
    out.flush().expect("flush");
    println!("weights {}", weights.digest_hex());
    println!("games {}", games);
    println!("rows {}", rows);
    println!("out {}", out_path);
}
