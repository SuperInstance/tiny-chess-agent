# RESULTS — tiny chess agent (shared weights, side contexts)

Task: cp-04 (chess-plato). Output: `distributed-edge/tiny-chess-agent/`.
Date: 2026-12-30. Host: Linux x86_64, rustc 1.99.1, cargo 1.99.1.

Evidence labels used below:

- **[MEASURED]** — a number produced by a run in this directory (log in `logs/`).
- **[TEST]** — asserted by a test in this crate (name given).
- **[LOG]** — captured in `logs/<file>`.
- **[DESIGN]** — a requirement or interpretation taken from `chess-plato/DESIGN.md` or the task brief.
- **[UNVERIFIED]** — claimed somewhere but not checked here.

## 1. What was built

| component | where | what it does |
|-----------|-------|--------------|
| shared weight matrix | `crates/agent-core/src/weights.rs` | 435 `i32` weights: 6x64 piece-square tables, material values, 32 linear feature weights, 13 reason-rule weights; canonical encoding + SHA-256 digest |
| feature view | `crates/agent-core/src/features.rs` | board -> 32 `i16` features per candidate move; own attack/defender counters; FNV digest of the `chess-core` tensor view |
| policy head | `crates/agent-core/src/policy.rs` | integer score per legal move, quantized argmax, SplitMix64 tie-break |
| reason layer | `crates/agent-core/src/reason.rs` | 13-rule vocabulary, 12-detail vocabulary, EBNF grammar, parser, rule selection scored by the same matrix |
| side contexts | `crates/agent-core/src/side.rs` | side bit + seed only; both sides read the same matrix |
| ternary mode | `crates/agent-core/src/ternary.rs` | sign quantization of features and weights with the de-04 two-bits-per-trit packing (`ternary-engine`) |
| game runner | `crates/agent-core/src/game.rs` | full legal game to checkmate / stalemate / 50-move / ply cap (200); transcript digest |
| dataset writer | `crates/agent-core/src/dataset.rs`, `src/json.rs` | one JSONL row per ply, house escaping rules from `verdict-weight` |
| binaries | `crates/agent-host/src/bin/*` | `tiny-chess-play`, `tiny-chess-dataset`, `tiny-chess-bench` |

Source size: 3,577 lines across 23 Rust files (2,875 in `src/`, 702 in
the integration tests) **[MEASURED]**.

Zero third-party dependencies. The `Cargo.lock` holds exactly five packages, all
of them local path crates: `tiny-chess-agent-core`, `tiny-chess-agent-host`,
`chess-core` (cp-02), `plato-room-core` (cp-03) and `ternary-engine` (de-04)
**[MEASURED]** **[LOG]** `logs/lock-packages.log`.

## 2. Gates (all run in this directory)

| gate | result | evidence |
|------|--------|----------|
| `cargo test` | 83 passed, 0 failed | **[LOG]** `logs/test-debug.log` |
| `cargo test --release` | 83 passed, 0 failed | **[LOG]** `logs/test-release.log` |
| `cargo clippy --all-targets -- -D warnings` | clean, exit 0 | **[LOG]** `logs/clippy.log` |
| `cargo fmt --all --check` | clean, exit 0 | **[LOG]** `logs/fmt-check.log` |
| `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` | clean, exit 0 | **[LOG]** `logs/doc.log` |

`bash scripts/validate.sh` runs all five and writes the logs **[MEASURED]**.

## 3. The weight digest is the same on both sides

The model identity is the SHA-256 of the canonical encoding of the one weight
matrix (magic `TCAW`, version byte, weight count, then the 435 weights in a
fixed order, little-endian, the `plato-room-core` canonical encoder):

```
c47ffc66520c2b3857c52b3556e126f656b3400ae84be046a74e7c122a2720e8
```

- White and Black return the **same bytes** for this digest **[TEST]**
  `both_sides_read_the_same_weight_digest_bit_for_bit` (compares the raw
  `as_bytes()`, not the hex).
- The digest is pinned in the test suite, so changing a weight is a visible,
  deliberate act **[TEST]** `the_hand_initialised_matrix_has_the_pinned_digest`,
  `the_weight_digest_is_pinned`.
- Every ply of every game records the same digest, and the dataset rows carry
  it **[TEST]** `the_two_sides_of_a_game_use_the_same_weights`.

Side contexts differ **only** in the side bit and the seed: `SideContext` holds
a `u8` side and a `u64` seed, and both read the same matrix
**[DESIGN]** (the shared-model requirement of `chess-plato/DESIGN.md` section 3).

## 4. Determinism

| game | transcript digest |
|------|-------------------|
| seed 1, exact mode | `06d3a38aae89429238e1070a8a5d700c5bfac6fc278b446bb67dbddae750d21a` |
| seed 7, exact mode | `7f0f263d13292947a8b1b45ac4dfcacb301e102eda9e75bcfa2a0a86919a7ca6` |
| seed 42, exact mode | `4edfc8c4b19794e262a210534c81c5a6dd6a5a116be4a94557edacaac463f1fd` |
| seed 1, ternary mode | `c446488a29bbdc27687683d934c72d2047d6ea260789b38fd56d5f8312a76791` |

- These digests are **pinned constants** in the test suite **[TEST]**
  `the_transcript_digests_are_pinned`. The same test file runs in the debug
  and in the release build, so a divergence between the two builds fails one
  of the two runs **[MEASURED]** (both `cargo test` and `cargo test --release`
  pass against the same four constants).
- Two runs of the same game in one process produce identical moves, tokens,
  reasons and commitments **[TEST]** `the_moves_of_two_runs_are_identical`.
- 24 seeds give **24 distinct transcripts** in the exact mode and 24 in the
  ternary mode **[MEASURED]** **[LOG]** `logs/seed-diversity.log`.
- The seed changes the play, not only the salts: seeds 1 and 2 differ in
  **126 of 200 plies**, seeds 1 and 7 in 108 of 200, seeds 7 and 42 in 52 of
  171 **[MEASURED]** **[LOG]** `logs/seed-diversity.log`.

The seed reaches the moves through the **quantized argmax**: scores are
compared on a grid of 16, so moves inside one grid cell tie and the
side-seeded SplitMix64 stream picks among them. No jitter is ever added to a
score, so the head stays a deterministic argmax **[DESIGN]**.

## 5. Games

24 seeded games per mode, all played to a legal termination and replayed ply
by ply against `chess-core` (**[MEASURED]**, **[LOG]** `logs/census-exact.log`,
`logs/census-ternary.log`):

| termination | exact mode | ternary mode |
|-------------|-----------|--------------|
| checkmate | 2 | 8 |
| stalemate | 0 | 1 |
| 50-move rule | 16 | 11 |
| ply cap (200) | 6 | 4 |

- Every ply of every game is legal and is validated by replaying the game from
  the start with `chess-core` **[TEST]** `twenty_seeded_games_play_out_legally`
  and `twenty_seeded_games_play_out_legally_in_the_ternary_mode` (20 games per
  mode in the test, 24 per mode in the census).
- The chosen move is always in the scored legal list, and the recorded score
  is the score of that move **[TEST]** `the_chosen_move_is_always_in_the_legal_list`.
- Every final position matches its recorded termination (checkmate means
  `Status::Checkmate`, a fifty-move end means the halfmove clock reached
  100) **[TEST]** `every_game_ends_with_a_legal_terminal_position`.
- The endings are not degenerate: 16 distinct (termination, length) pairs over
  24 exact-mode seeds **[MEASURED]**.

## 6. Budget

| item | value | evidence |
|------|-------|----------|
| weights | 435 `i32` (384 piece-square + 6 material + 32 linear + 13 rule) | **[TEST]** `the_weight_count_is_documented_and_stable` |
| weight bytes | 1,740 B | **[TEST]** same test |
| canonical encoding | 1,748 B (magic + version + count + weights) | **[TEST]** `the_canonical_encoding_is_stable` |
| feature vector | 32 `i16` = 64 B per candidate move | **[DESIGN]** |
| decision arithmetic | `i32` weights, `i16` features, `i64` accumulation | **[TEST]** `the_decision_path_has_no_floating_point` |
| game time, release | 2.13 ms/game (20 games, 3,351 plies), 2.47 ms/game over 200 games | **[MEASURED]** **[LOG]** `logs/bench-release.log` |
| game time, debug (opt-level 1) | 3.77 ms/game (20 games, 3,351 plies) | **[MEASURED]** **[LOG]** `logs/bench-debug.log` |
| throughput, release | ~79,000 plies/s (exact), ~64,000 plies/s (ternary) | **[MEASURED]** **[LOG]** `logs/bench-release.log` |

The bench binary uses `f64` **only** to print milliseconds per game; the
agent core itself contains no float at all **[TEST]**
`the_decision_path_has_no_floating_point` (the test scans the crate sources
line by line, skipping comments).

## 7. Feature view and quantization

- The board is the 64-square mailbox of `chess-core`; the agent reads it
  directly and never materialises the tensor view in the hot path.
- A candidate move yields a fixed-size vector of **32 `i16` values**
  **[DESIGN]**. The full table is in the crate documentation of
  `features.rs` and in the README.
- Every feature is an exact small integer (a count, a rank, a file, a flag, a
  bounded distance), so **no fractional quantization is applied** and no
  information is lost **[DESIGN]**. The alternative "Q32.32 everywhere"
  reading of the brief is therefore not needed for the exact mode.
- **Ternary feature mode** (design, implemented): the features are quantized
  to trits `{-1, 0, +1}` and multiplied by the sign projection of the same
  weights, using the two-bits-per-trit packing of `ternary-engine` (de-04)
  through `ternary_engine::ternary::trit_code` and `code_to_weight`. The dot
  product is scaled by the fixed integer factor 16 so that it stays in the
  same ballpark as the exact mode; there is no float anywhere. The ternary
  mode plays different games from the exact mode **[TEST]**
  `the_modes_give_different_transcripts` **[MEASURED]** (8 checkmates and a
  stalemate over 24 ternary games).

## 8. Reason layer

- Grammar: `side SP ply SP rule [SP detail]`, with a closed vocabulary of
  13 rules and 12 details **[DESIGN]**. Example: `white p12 capture pawn`.
- The rule that is picked is scored by the **same** weight matrix that scores
  the moves; the rule weights live in the matrix and are read from there
  **[TEST]** `the_reason_weights_are_shared_with_the_policy` (raising the
  weight of `quiet` makes every reason `quiet`).
- Every reason of 20 exact-mode games and of 8 ternary-mode games parses
  back to the same side, ply, rule and detail it was rendered from
  **[TEST]** `every_reason_of_twenty_games_is_inside_the_grammar`,
  `every_reason_of_the_ternary_mode_is_inside_the_grammar`,
  `the_reason_uses_only_the_closed_vocabulary`.

## 9. Commitments are room-compatible

- Every ply carries a fresh 32-byte salt derived from `(seed, ply)` and the
  commitment `SHA-256(salt || reason_text)`.
- The commitment is produced with `plato_room_core::Commitment`, so it is the
  room format **by construction**; the test additionally recomputes
  `SHA-256(salt || reason)` and compares the raw bytes **[TEST]**
  `the_commitment_is_sha256_of_salt_and_reason`,
  `the_emitted_commitments_match_the_room_core_format`.
- Salts are unique per ply and depend on the seed and the ply **[TEST]**
  `every_ply_has_its_own_salt`, `the_salt_depends_on_the_seed_and_the_ply`.

## 10. Dataset

One JSONL row per ply with `fen`, `ply`, `side`, `token`, `chosen`,
`reason`, `rule`, `commitment`, `salt`, `weight_digest`,
`legal_moves` and `scores` **[DESIGN]** (the row shape of
`chess-plato/DESIGN.md` section 5).

- The escaping is the house rule set copied from `verdict-weight`
  (`weightloom/crates/verdict-weight/src/json.rs`) **[TEST]**
  `the_escaping_follows_the_house_rules`, `non_ascii_text_is_passed_through`.
- The file is byte-stable **[TEST]** `the_jsonl_file_is_byte_stable`.

## 11. Minimum supported Rust version

- The crates are written to the **1.70 language level** and declare
  `rust-version = "1.77"`, because the two path crates they build on
  (`chess-core`, `plato-room-core`) declare 1.77 **[MEASURED]**.
- `cargo +1.70 check` therefore stops with
  *"package `tiny-chess-agent-host` cannot be built because it requires rustc 1.77 or newer"*
  (the same gate is reported for `plato-room-core` and `chess-core`, which
  declare 1.77 as well) — a version gate on declared metadata, not a language
  error **[MEASURED]** **[LOG]** `logs/msrv-1.70.log`.
- With the version gate lifted (`cargo +1.70 test --ignore-rust-version`) the
  whole workspace **compiles and all 83 tests pass on rustc 1.70.0**
  **[MEASURED]** **[LOG]** `logs/msrv-1.70-ignore.log`. The lock file is
  aside for that run, as the brief allows.

## 12. Honest limits

- The agent is a one-ply scorer with hand-initialised weights. It is a
  playable, deterministic opponent, not a strong one **[MEASURED]** (16 of 24
  exact-mode games end in a 50-move draw).
- The material term is greedy and divided by two; the agent takes free
  material even when a quieter continuation would be better **[DESIGN]**.
- Threefold repetition and insufficient material are not implemented, because
  the underlying chess core does not implement them either. A game ends on
  checkmate, stalemate, the 50-move rule or the ply cap **[DESIGN]**.
- The score grid of 16 is a design choice that trades a little move quality
  for seed sensitivity; a grid of 1 would make the seed nearly irrelevant
  (measured during development: with no score grid at all — equivalent to a
  grid of 1 — seeds 1 and 2 produced **identical** move sequences, 0 of 153
  plies differing) **[MEASURED]**.
- Host-only. Nothing here has been compiled for, or run on, microcontroller
  hardware **[UNVERIFIED]** for any MCU target.
