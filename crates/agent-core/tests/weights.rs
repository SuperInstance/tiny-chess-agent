//! The shared weight store: canonical encoding, digest and side identity.

use tiny_chess_agent_core::side::SideContext;
use tiny_chess_agent_core::weights::WeightMatrix;
use tiny_chess_agent_core::FEATURE_LEN;

/// The digest of the hand-initialised weight matrix.
///
/// Pinned so that a change of the weights is a visible, deliberate act, and
/// so that the debug and the release build are checked against the same
/// value.
const WEIGHT_DIGEST: &str = "c47ffc66520c2b3857c52b3556e126f656b3400ae84be046a74e7c122a2720e8";

#[test]
fn the_hand_initialised_matrix_has_the_pinned_digest() {
    let w = WeightMatrix::hand_initialized();
    assert_eq!(w.digest_hex(), WEIGHT_DIGEST);
}

#[test]
fn the_canonical_encoding_is_stable() {
    let a = WeightMatrix::hand_initialized().canonical_bytes();
    let b = WeightMatrix::hand_initialized().canonical_bytes();
    assert_eq!(a, b);
    // magic (u32 length + 4 bytes) + version + count + 435 weights.
    assert_eq!(a.len(), 4 + 4 + 1 + 4 + 435 * 4);
}

#[test]
fn both_sides_read_the_same_weight_digest_bit_for_bit() {
    let w = WeightMatrix::hand_initialized();
    let white = SideContext::new(11, 0);
    let black = SideContext::new(11, 1);
    assert_eq!(
        white.weight_digest(&w).as_bytes(),
        black.weight_digest(&w).as_bytes()
    );
    assert_eq!(white.weight_digest(&w), w.digest());
}

#[test]
fn the_weight_count_is_documented_and_stable() {
    let w = WeightMatrix::hand_initialized();
    assert_eq!(w.weight_count(), 435);
    assert_eq!(w.weight_bytes(), 1740);
    assert_eq!(w.linear.len(), FEATURE_LEN);
}

#[test]
fn any_weight_change_changes_the_digest() {
    let base = WeightMatrix::hand_initialized();
    let mut moved = base.clone();
    moved.pst[0][35] += 1;
    assert_ne!(base.digest(), moved.digest());
    let mut scaled = base.clone();
    scaled.material[0] += 1;
    assert_ne!(base.digest(), scaled.digest());
    let mut tuned = base.clone();
    tuned.linear[0] += 1;
    assert_ne!(base.digest(), tuned.digest());
}

#[test]
fn the_decision_path_has_no_floating_point() {
    // The weight store, the feature view and the score are all integer types.
    let w = WeightMatrix::hand_initialized();
    let _: i32 = w.linear[0];
    let _: i32 = w.pst_value(1, 12, 0);
    let _: i16 = tiny_chess_agent_core::FeatureVector::zero().get(0);
}
