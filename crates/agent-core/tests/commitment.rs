//! The per-move reason commitments, in the room-core format.

use plato_room_core::{sha256, Commitment};
use tiny_chess_agent_core::game::derive_salt;
use tiny_chess_agent_core::{play_game, GameConfig, WeightMatrix};

#[test]
fn the_commitment_is_sha256_of_salt_and_reason() {
    let salt = derive_salt(1, 0);
    let reason = "white p0 centralize center";
    let mut pre = Vec::new();
    pre.extend_from_slice(&salt);
    pre.extend_from_slice(reason.as_bytes());
    let expected = sha256(&pre);
    let commitment = Commitment::new(salt, reason);
    assert_eq!(commitment.digest.as_bytes(), &expected);
    assert!(commitment.verify(reason));
    assert!(commitment.verify_with(&salt, reason));
}

#[test]
fn the_emitted_commitments_match_the_room_core_format() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    for p in &g.plies {
        let commitment = Commitment::new(p.salt, &p.reason);
        assert_eq!(commitment.digest, p.commitment);
        assert!(commitment.verify(&p.reason));
        assert!(!commitment.verify("some other reason"));
    }
}

#[test]
fn every_ply_has_its_own_salt() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    let mut salts: Vec<[u8; 32]> = Vec::new();
    for p in &g.plies {
        assert!(!salts.contains(&p.salt), "salt reused at ply {}", p.ply);
        salts.push(p.salt);
    }
}

#[test]
fn a_different_salt_gives_a_different_commitment() {
    let a = Commitment::new([1u8; 32], "white p0 quiet");
    let b = Commitment::new([2u8; 32], "white p0 quiet");
    assert_ne!(a.digest, b.digest);
}

#[test]
fn the_salt_depends_on_the_seed_and_the_ply() {
    assert_ne!(derive_salt(1, 0), derive_salt(1, 1));
    assert_ne!(derive_salt(1, 0), derive_salt(2, 0));
    assert_eq!(derive_salt(1, 0), derive_salt(1, 0));
}
