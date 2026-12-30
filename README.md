# tiny-chess-agent

A tiny, deterministic chess agent that plays **both sides of a game with the
same weights** and explains every move in a few words.

The whole agent is one integer weight matrix. White and Black read the same
matrix — the digest of that matrix is the model's identity, and it is
bit-identical for both sides. The only thing that differs between the two
players is a side bit and a seed, which drive the deterministic tie-breaks.

- **No floating point.** Features are `i16` counts and flags, weights are
  `i32`, the score accumulates in `i64`. There is no `f32` anywhere in the
  decision path.
- **No learning step, no external data.** The weights are the classic
  hand-initialised piece-square tables plus a small set of hand-tuned threat
  terms.
- **Fully deterministic.** The same weights and the same seed always produce
  the same game, byte for byte, in debug and in release builds.
- **Room-ready.** Every move carries a per-move salt and the commitment
  `SHA-256(salt || reason)` in the exact format the PLATO chess room
  publishes, so the reasons can be handed to a room without a format change.

## Quickstart

```sh
cd .research-cache/distributed-edge/tiny-chess-agent
cargo test                 # 83 tests, debug
cargo test --release       # 83 tests, release
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

`scripts/validate.sh` runs all five gates and writes the output to `logs/`.

## The three binaries

### `tiny-chess-play` — play one game

```sh
cargo run --release --bin tiny-chess-play -- --seed 1 --plies 24
```

```
weights c47ffc66520c2b3857c52b3556e126f656b3400ae84be046a74e7c122a2720e8
mode exact
p  0 white Pd4    score      81 reason "white p0 centralize center" commitment 473ab1ab...
p  1 black pd5    score      81 reason "black p1 centralize center" commitment 281a4b61...
...
result * termination fifty-move plies 163
transcript 06d3a38aae89429238e1070a8a5d700c5bfac6fc278b446bb67dbddae750d21a
final-fen 8/3k3p/8/8/8/3R4/P1P1K1PP/8 b - - 100 82
```

Flags: `--seed N`, `--plies N` (default 200), `--mode exact|ternary`.

### `tiny-chess-dataset` — write a dataset

```sh
cargo run --release --bin tiny-chess-dataset -- --games 20 --seed 1 --out dataset.jsonl
```

One JSON object per played ply, one object per line:

```json
{"fen":"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","ply":0,"side":0,"token":"Pd4","chosen":"d2d4","reason":"white p0 centralize center","rule":"centralize","commitment":"...","salt":"...","weight_digest":"c47ffc66...","legal_moves":["a2a3","b2b3",...],"scores":[...]}
```

### `tiny-chess-bench` — measure the game-time budget

```sh
cargo run --release --bin tiny-chess-bench -- --games 20 --seed 1
```

## The weight matrix

| block | shape | count |
|-------|-------|-------|
| piece-square tables | 6 kinds x 64 squares, `i32` | 384 |
| material values | 6 kinds, `i32` | 6 |
| linear feature weights | 32 features, `i32` | 32 |
| reason-rule weights | 13 rules, `i32` | 13 |
| **total** | | **435** (`1_740` bytes) |

The matrix is encoded canonically (magic `TCAW`, version byte, weight count,
then the weights in a fixed order) and hashed with SHA-256. The digest is the
model identity:

```
c47ffc66520c2b3857c52b3556e126f656b3400ae84be046a74e7c122a2720e8
```

The piece-square tables are stored rank 8 first and read with a rank mirror
for Black, so the *same* table serves both sides.

## The feature view

For every candidate move the agent builds a fixed-size vector of **32 `i16`
values** from the 64-square mailbox board: piece kind, origin and destination
file and rank, distance from the centre, capture and promotion flags, check
flags, mobility, defenders, attackers, king-safety counts, development, pawn
advance, castling rights, the side bit, the ply, and piece counts.

Every feature is an exact small integer, so no fractional quantization is
needed and no information is lost. The scores are accumulated in `i64`.

There is a second mode, **ternary**: the feature vector is quantized to trits
`{-1, 0, +1}` and multiplied by the sign projection of the same weights, using
the two-bits-per-trit packing of the `ternary-engine` crate. The ternary mode
is a real alternative head, not a relabelling: it produces different games.

## The policy head

```
score = pst(piece kind, destination, side)
      + material(captured kind) / 2        (when the move captures)
      + material(promoted kind) / 2        (when the move promotes)
      + sum_i linear[i] * feature[i]       (exact mode)
        or 16 * sum_i sign(linear[i]) * sign(feature[i])   (ternary mode)
```

Scores are compared on a grid of 16: two moves whose scores fall in the same
grid cell tie, and the side-seeded SplitMix64 stream picks among them. The
head is therefore a deterministic argmax — no jitter is ever added to a score
— while the seed still has a visible effect on the game.

## The reason layer

The reason of a move is produced from a closed grammar:

```
reason  := side SP ply SP rule [ SP detail ]
side    := "white" | "black"
ply     := "p" DIGITS
rule    := capture | check | develop | centralize | king-safety
           | hanging-material | promote | castle | ep-capture
           | double-push | threat | defend | quiet
detail  := pawn | knight | bishop | rook | queen | king
           | center | king-side | queen-side | back-rank | trade | edge
```

Example: `white p12 capture pawn`.

The rule that is picked is scored by the **same** weight matrix that scores
the moves; the rule weights live in the matrix and are read from there. Only
the side bit and the side seed are side-specific.

## Commitments

Each ply carries a fresh 32-byte salt derived from `(seed, ply)` and the
published commitment `SHA-256(salt || reason_text)`. The format is the one
the PLATO room publishes, so a reason produced here can be committed in a
room without any conversion.

## Determinism

- The same weights and seed give the same transcript digest, in debug and in
  release builds (the digests are pinned in the test suite).
- Two runs of the same game produce identical move tokens, reasons and
  commitments.
- The salt of a ply depends only on `(seed, ply)`, so a replay reproduces the
  commitments.

## Limits

- The agent is a one-ply scorer with hand-initialised weights. It is a
  playable, deterministic opponent, not a strong one: it reaches checkmates,
  stalemates, 50-move draws and the ply cap depending on the seed.
- The material term is greedy, so the agent takes free material even when a
  quieter continuation would be better.
- Threefold repetition and insufficient material are not implemented (the
  underlying chess core does not implement them either); a game therefore
  ends on checkmate, stalemate, the 50-move rule or the ply cap.
- The crates are host-only. Nothing here has been compiled for or run on
  microcontroller hardware.

## License

MIT OR Apache-2.0. See `LICENSE-MIT` and `LICENSE-APACHE`.