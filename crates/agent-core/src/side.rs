//! Side contexts: the only thing that differs between the two players.
//!
//! A [`SideContext`] is a side bit and a seed. **There is no per-side weight
//! vector**: both players read the same [`WeightMatrix`], so the weight digest
//! of a game is the digest of one structure and is bit-identical for White and
//! Black. The side bit selects the reading of the shared piece-square tables
//! (rank mirror) and the seed drives the deterministic tie-breaks.

use plato_room_core::Digest;

use crate::splitmix::SplitMix64;
use crate::weights::WeightMatrix;

/// Salt mixed into the per-side seed derivation.
pub const SIDE_SEED_SALT: [u64; 2] = [0x0000_0000_0000_0000, 0xA5A5_5A5A_5A5A_5A5A];

/// The context of one side of a game.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SideContext {
    /// Side bit (0 = White, 1 = Black).
    pub side: u8,
    /// The side seed.
    pub seed: u64,
}

impl SideContext {
    /// Derive the context of one side from the game seed.
    ///
    /// White and Black differ only in the side bit and in the seed: the seed
    /// is `mix(game_seed XOR salt(side))`, so the two sides never share a
    /// stream.
    pub fn new(game_seed: u64, side: u8) -> SideContext {
        let idx = (side & 1) as usize;
        let mut rng = SplitMix64::new(game_seed ^ SIDE_SEED_SALT[idx]);
        let seed = rng.next_u64();
        SideContext { side, seed }
    }

    /// The digest of the shared weight matrix, as seen from this side.
    ///
    /// The two sides of a game must return the same value: that is the
    /// machine-checkable form of "both sides run the same weights".
    pub fn weight_digest(&self, w: &WeightMatrix) -> Digest {
        w.digest()
    }

    /// The per-ply mixer seed for this side.
    pub fn ply_seed(&self, ply: u16) -> u64 {
        self.seed ^ ((u64::from(ply) + 1).wrapping_mul(crate::splitmix::GOLDEN_GAMMA))
    }
}

impl Default for SideContext {
    fn default() -> Self {
        SideContext::new(0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::SideContext;
    use crate::weights::WeightMatrix;

    #[test]
    fn the_two_sides_get_different_seeds() {
        let white = SideContext::new(7, 0);
        let black = SideContext::new(7, 1);
        assert_ne!(white.seed, black.seed);
        assert_ne!(white.side, black.side);
    }

    #[test]
    fn the_two_sides_read_the_same_weight_digest() {
        let w = WeightMatrix::hand_initialized();
        let white = SideContext::new(7, 0);
        let black = SideContext::new(7, 1);
        assert_eq!(white.weight_digest(&w), black.weight_digest(&w));
        assert_eq!(white.weight_digest(&w), w.digest());
    }

    #[test]
    fn ply_seeds_differ_per_ply() {
        let ctx = SideContext::new(1, 0);
        assert_ne!(ctx.ply_seed(0), ctx.ply_seed(1));
    }
}
