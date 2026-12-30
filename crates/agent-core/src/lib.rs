//! # tiny-chess-agent-core
//!
//! A tiny, deterministic chess agent with **one shared weight matrix** and
//! **side-specific contexts**.
//!
//! - **One weight store.** A [`WeightMatrix`] holds 435 `i32` weights
//!   (piece-square tables, material values, linear feature weights, reason
//!   weights). Both sides of a game read the same matrix; its canonical
//!   SHA-256 digest is therefore identical for White and Black.
//! - **Integer only.** Features are `i16` counts and flags, weights are
//!   `i32`, the decision accumulates in `i64`. There is no `f32` and no
//!   floating point anywhere in the decision path. The ternary mode
//!   quantizes features to trits with the de-04 `ternary-engine` packing.
//! - **Deterministic.** The policy is a seeded argmax (SplitMix64 tie-break)
//!   over the legal moves of `chess-core`; the same weights and seeds always
//!   give the same game, in debug and in release builds alike.
//! - **Room-compatible.** Every ply carries a per-move salt and the
//!   commitment `SHA-256(salt || reason)` in the exact format of the
//!   PLATO room (`plato-room-core::Commitment`), so the reasons can be
//!   published straight into a room without a format change.
//!
//! See the workspace `README.md` for the user-facing description and
//! `RESULTS.md` for the measured evidence.

#![forbid(unsafe_code)]

pub mod dataset;
pub mod features;
pub mod game;
pub mod json;
pub mod policy;
pub mod reason;
pub mod side;
pub mod splitmix;
pub mod ternary;
pub mod weights;

pub use dataset::{rows_from_game, write_jsonl, DatasetRow};
pub use features::{features_for_move, FeatureVector, FEATURE_LEN, FEATURE_NAMES};
pub use game::{
    play_game, transcript_digest, GameConfig, GameResult, PlySummary, Termination,
    DEFAULT_MAX_PLIES,
};
pub use json::Json;
pub use policy::{choose_move, score_move, score_moves, FeatureMode, ScoredMove};
pub use reason::{explain, ReasonDetail, ReasonParts, ReasonRule, RULE_COUNT};
pub use side::SideContext;
pub use splitmix::SplitMix64;
pub use ternary::ternary_dot;
pub use weights::WeightMatrix;
