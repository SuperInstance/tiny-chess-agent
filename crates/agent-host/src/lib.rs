//! Host side of the tiny chess agent: argument parsing and shared printing
//! helpers for the three binaries.
//!
//! The binaries are deliberately small: they parse `--key value` arguments,
//! run the agent core and print what happened. No third-party crates.

#![forbid(unsafe_code)]

use tiny_chess_agent_core::GameResult;

/// A parsed `--key value` argument list.
#[derive(Clone, Debug, Default)]
pub struct Args {
    /// The raw arguments, without the program name.
    pub raw: Vec<String>,
}

impl Args {
    /// Parse the arguments that follow the program name.
    pub fn parse<I: IntoIterator<Item = String>>(it: I) -> Args {
        Args {
            raw: it.into_iter().collect(),
        }
    }

    /// The value of a flag, if present.
    ///
    /// The flag may be written with or without the leading dashes.
    pub fn get(&self, name: &str) -> Option<&str> {
        let want = name.trim_start_matches('-');
        let mut it = self.raw.iter();
        while let Some(arg) = it.next() {
            if arg.trim_start_matches('-') == want {
                return it.next().map(|s| s.as_str());
            }
        }
        None
    }

    /// The value of a flag parsed as an unsigned integer.
    pub fn get_u64(&self, name: &str) -> Option<u64> {
        self.get(name).and_then(|v| v.parse().ok())
    }

    /// The value of a flag parsed as a 16-bit unsigned integer.
    pub fn get_u16(&self, name: &str) -> Option<u16> {
        self.get(name).and_then(|v| v.parse().ok())
    }

    /// True when the flag is present.
    pub fn has(&self, name: &str) -> bool {
        self.raw.iter().any(|a| a == name)
    }
}

/// Print the move list of a game: token, score, reason and commitment.
pub fn print_game(game: &GameResult) {
    println!("weights {}", game.weight_digest.to_hex());
    println!("mode {}", game.mode.name());
    for p in &game.plies {
        println!(
            "p{:3} {} {:6} score {:7} reason \"{}\" commitment {}",
            p.ply,
            if p.side == 0 { "white" } else { "black" },
            p.token,
            p.score,
            p.reason,
            p.commitment.to_hex()
        );
    }
    println!(
        "result {} termination {} plies {}",
        game.result,
        game.termination.name(),
        game.plies.len()
    );
    println!("transcript {}", game.transcript.to_hex());
    println!("final-fen {}", game.final_fen);
}

#[cfg(test)]
mod tests {
    use super::Args;

    #[test]
    fn flags_are_parsed() {
        let args = Args::parse(
            ["--seed", "7", "--mode", "ternary"]
                .iter()
                .map(|s| s.to_string()),
        );
        assert_eq!(args.get("seed"), Some("7"));
        assert_eq!(args.get_u64("seed"), Some(7));
        assert_eq!(args.get("mode"), Some("ternary"));
        assert!(args.get("missing").is_none());
    }
}
