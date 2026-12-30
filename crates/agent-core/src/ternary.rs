//! Ternary feature mode: the sign projection of the shared weight vector
//! against sign-quantized features.
//!
//! The packing convention is the de-04 house format from `ternary-engine`
//! (`ternary-engine/src/ternary.rs`): two bits per trit, sixteen trits per
//! `u32` word, little-endian trit order, with the code `01` meaning +1 and
//! `10` meaning -1. Decoding goes through `ternary_engine::ternary::trit_code`
//! and `code_to_weight`, so the trit encoding is the same bytes the rest of
//! the estate uses.
//!
//! Quantization: a feature value `x` is mapped to the trit `sign(x)` and a
//! weight `w` to the trit `sign(w)`. The score contribution is therefore
//! `sign(w_i) * sign(x_i)`, an integer in `-1..=1` per feature. The dot
//! product is scaled by [`TERNARY_SCALE`] so that its magnitude stays
//! comparable with the exact integer mode; this is a fixed integer scale, not
//! a floating-point value. No `f32` exists anywhere in the decision path.

use ternary_engine::ternary::{code_to_weight, trit_code};

/// Trits packed into one `u32` word (de-04 convention).
pub const TRITS_PER_WORD: usize = 16;

/// Integer scale applied to the ternary dot product.
///
/// The exact mode accumulates `linear[i] * feature[i]` in `i64`; the ternary
/// mode accumulates `sign(linear[i]) * sign(feature[i])` in `i32`. The
/// factor restores a comparable decision scale without introducing a float.
pub const TERNARY_SCALE: i32 = 16;

// `usize::div_ceil` is Rust 1.73; the crates here are written to the 1.70
// language level, so the rounding is spelled out.
#[allow(clippy::manual_div_ceil)]
fn word_count(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        (len + TRITS_PER_WORD - 1) / TRITS_PER_WORD
    }
}

/// Pack the signs of `values` into de-04 trit words.
pub fn pack_signs(values: &[i32]) -> Vec<u32> {
    let mut out = vec![0u32; word_count(values.len())];
    for (i, &v) in values.iter().enumerate() {
        let code = if v > 0 {
            1u32
        } else if v < 0 {
            2u32
        } else {
            0u32
        };
        let w = i / TRITS_PER_WORD;
        let j = i % TRITS_PER_WORD;
        out[w] |= (code & 3) << (2 * j);
    }
    out
}

/// Decode the trit at position `j` of a packed word.
pub fn trit_at(word: u32, j: usize) -> i32 {
    code_to_weight(trit_code(word, j as u32))
}

/// Signed ternary dot product of two sign-quantized vectors.
///
/// Returns the scaled value: `TERNARY_SCALE * sum_i sign(w_i) * sign(x_i)`.
pub fn ternary_dot(weights: &[i32], features: &[i16]) -> i32 {
    let w_words = pack_signs(weights);
    let f_values: Vec<i32> = features.iter().map(|&x| i32::from(x)).collect();
    let f_words = pack_signs(&f_values);
    let mut acc = 0i32;
    for (wi, &ww) in w_words.iter().enumerate() {
        for j in 0..TRITS_PER_WORD {
            let idx = wi * TRITS_PER_WORD + j;
            if idx >= features.len() {
                break;
            }
            let w = trit_at(ww, j);
            let f = trit_at(f_words[wi], j);
            acc += w * f;
        }
    }
    acc * TERNARY_SCALE
}

#[cfg(test)]
mod tests {
    use super::{pack_signs, ternary_dot, trit_at, TRITS_PER_WORD};
    use std::cmp::Ordering;

    #[test]
    fn signs_round_trip_through_the_house_packing() {
        let values = [1i32, -1, 0, 5, -7, 0, 3];
        let words = pack_signs(&values);
        for (i, &v) in values.iter().enumerate() {
            let got = trit_at(words[i / TRITS_PER_WORD], i % TRITS_PER_WORD);
            let want = match v.cmp(&0) {
                Ordering::Greater => 1,
                Ordering::Less => -1,
                Ordering::Equal => 0,
            };
            assert_eq!(got, want, "index {}", i);
        }
    }

    #[test]
    fn dot_counts_matching_signs() {
        let weights = [10i32, -4, 0, 7];
        let features = [3i16, 5, -2, -9];
        // sign pairs: (+,+)=1, (-,+)=-1, (0,-)=0, (+,-)=-1 -> sum -1
        assert_eq!(ternary_dot(&weights, &features), -16);
    }

    #[test]
    fn zero_features_give_zero() {
        assert_eq!(ternary_dot(&[1, 2, 3], &[0, 0, 0]), 0);
    }
}
