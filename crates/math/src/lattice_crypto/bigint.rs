//! Big integer types for lattice cryptography.
//!
//! Lattice cryptography requires operations with integers modulo q,
//! where q can be large (e.g., 3329 for Kyber, or larger).

pub use num_bigint::BigInt as LatticeBigInt;

use alloc::vec::Vec;
use num_traits::Signed;

/// Reduces a vector of big integers modulo q.
pub fn vec_mod_q(vec: &[LatticeBigInt], q: &LatticeBigInt) -> Vec<LatticeBigInt> {
    vec.iter().map(|x| {
        let mut r = x % q;
        if r.sign() == num_bigint::Sign::Minus {
            r += q;
        }
        r
    }).collect()
}

/// Computes the centered reduction: result in [-q/2, q/2)
pub fn centered_mod(x: &LatticeBigInt, q: &LatticeBigInt) -> LatticeBigInt {
    let mut r = x % q;
    if r.sign() == num_bigint::Sign::Minus {
        r += q;
    }
    
    // Center around 0
    let half_q = q / 2;
    if r > half_q {
        r - q
    } else {
        r
    }
}

/// Converts a vector to centered representation.
pub fn vec_centered_mod(vec: &[LatticeBigInt], q: &LatticeBigInt) -> Vec<LatticeBigInt> {
    vec.iter().map(|x| centered_mod(x, q)).collect()
}

/// Generates a random big integer in [0, q)
#[cfg(feature = "std")]
pub fn random_bigint(q: &LatticeBigInt) -> LatticeBigInt {
    use num_bigint::RandBigInt;
    
    let mut rng = rand::thread_rng();
    rng.gen_bigint_range(&LatticeBigInt::from(0), q)
}

/// Computes the infinity norm (max absolute value) of a vector.
pub fn infinity_norm(vec: &[LatticeBigInt]) -> LatticeBigInt {
    vec.iter()
        .map(|x| x.abs())
        .max()
        .unwrap_or_else(|| LatticeBigInt::from(0))
}

/// Checks if all elements of a vector are "small" (bounded by a bound).
pub fn is_small(vec: &[LatticeBigInt], bound: &LatticeBigInt) -> bool {
    vec.iter().all(|x| x.abs() <= *bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vec_mod_q() {
        let q = LatticeBigInt::from(10);
        let vec = vec![
            LatticeBigInt::from(15),
            LatticeBigInt::from(-3),
            LatticeBigInt::from(7),
        ];
        
        let result = vec_mod_q(&vec, &q);
        assert_eq!(result[0], LatticeBigInt::from(5));   // 15 % 10 = 5
        assert_eq!(result[1], LatticeBigInt::from(7));   // -3 % 10 = 7 (positive)
        assert_eq!(result[2], LatticeBigInt::from(7));
    }

    #[test]
    fn test_centered_mod() {
        let q = LatticeBigInt::from(10);
        
        // Values in [0, 5) stay positive
        assert_eq!(centered_mod(&LatticeBigInt::from(3), &q), LatticeBigInt::from(3));
        
        // Values in [5, 10) become negative
        assert_eq!(centered_mod(&LatticeBigInt::from(7), &q), LatticeBigInt::from(-3));
        
        // 5 is the boundary (stays positive in this implementation)
        assert_eq!(centered_mod(&LatticeBigInt::from(5), &q), LatticeBigInt::from(5));
    }

    #[test]
    fn test_infinity_norm() {
        let vec = vec![
            LatticeBigInt::from(-5),
            LatticeBigInt::from(10),
            LatticeBigInt::from(-3),
        ];
        
        assert_eq!(infinity_norm(&vec), LatticeBigInt::from(10));
    }
}
