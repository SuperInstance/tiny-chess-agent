# Changelog

All notable changes to this crate are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-30

### Added

- `tiny-chess-agent-core`: the shared weight matrix (435 `i32` weights) with a
  canonical SHA-256 digest, a fixed-size 32-slot `i16` feature view, a
  deterministic quantized-argmax policy head over the legal moves of
  `chess-core`, a compact template reason grammar scored by the same weight
  matrix, and per-move salted reason commitments in the PLATO room format.
- Ternary feature mode: the sign projection of the same weights against
  sign-quantized features, using the two-bits-per-trit packing of
  `ternary-engine`.
- Game runner: full legal self-play to checkmate, stalemate, the 50-move
  rule or a ply cap (200 by default), with a transcript digest.
- Dataset writer: one JSONL row per ply with the position, the legal moves,
  their scores, the chosen move, the reason and the commitment, using the
  house JSON escaping rules.
- `tiny-chess-agent-host`: the `tiny-chess-play`, `tiny-chess-dataset` and
  `tiny-chess-bench` binaries.
- Tests: weight-digest identity across sides, pinned transcript digests for
  debug and release, twenty seeded games validated against `chess-core` in
  both modes, a reason-grammar parser test, and a commitment test that checks
  the emitted digests against the room-core implementation.