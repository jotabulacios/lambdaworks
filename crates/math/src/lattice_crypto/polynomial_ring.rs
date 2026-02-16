//! Polynomial ring for Ring-LWE: ℤ_q[x]/(x^n + 1)
//!
//! Ring-LWE uses the polynomial ring where:
//! - Coefficients are in ℤ_q (integers modulo q)
//! - Multiplication is done modulo (x^n + 1)
//!
//! The modulus x^n + 1 is chosen because:
//! 1. It allows efficient multiplication using NTT (Number Theoretic Transform)
//! 2. It's irreducible over ℚ for n a power of 2
//! 3. It provides good security properties
//!
//! # Example
//!
//! ```
//! use lambdaworks_math::lattice_crypto::{PolynomialRing, PolynomialRingParams};
//!
//! // Parameters for Ring-LWE: degree 256, modulus 3329 (like Kyber)
//! let params = PolynomialRingParams::new(256, 3329);
//!
//! // Create polynomials
//! let a = PolynomialRing::from_coeffs(&[1, 2, 3], &params);
//! let b = PolynomialRing::from_coeffs(&[4, 5], &params);
//!
//! // Multiply (modulo x^256 + 1)
//! let c = a.mul(&b);
//! ```

use crate::lattice_crypto::bigint::{vec_mod_q, LatticeBigInt};
use alloc::vec::Vec;
use core::ops::{Add, Mul, Neg, Sub};
use num_traits::Signed;

/// Parameters for the polynomial ring.
#[derive(Debug, Clone, PartialEq)]
pub struct PolynomialRingParams {
    /// Degree n (must be a power of 2 for x^n + 1)
    degree: usize,
    /// Modulus q
    modulus: u64,
    /// Precomputed modulus as BigInt
    modulus_bigint: LatticeBigInt,
}

impl PolynomialRingParams {
    /// Creates new polynomial ring parameters.
    ///
    /// # Arguments
    ///
    /// * `degree` - Degree n (must be power of 2)
    /// * `modulus` - Modulus q
    ///
    /// # Panics
    ///
    /// Panics if degree is not a power of 2.
    pub fn new(degree: usize, modulus: u64) -> Self {
        assert!(degree.is_power_of_two(), "Degree must be a power of 2");
        assert!(modulus > 1, "Modulus must be greater than 1");

        Self {
            degree,
            modulus,
            modulus_bigint: LatticeBigInt::from(modulus),
        }
    }

    /// Returns the degree n.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Returns the modulus q.
    pub fn modulus(&self) -> u64 {
        self.modulus
    }

    /// Returns the modulus as BigInt.
    pub fn modulus_bigint(&self) -> &LatticeBigInt {
        &self.modulus_bigint
    }

    /// Checks if NTT can be used (q ≡ 1 mod 2n)
    pub fn supports_ntt(&self) -> bool {
        // NTT requires q ≡ 1 (mod 2n)
        let two_n = 2 * self.degree as u64;
        self.modulus % two_n == 1
    }
}

/// Polynomial in the ring ℤ_q[x]/(x^n + 1)
#[derive(Debug, Clone, PartialEq)]
pub struct PolynomialRing {
    /// Coefficients [a₀, a₁, ..., a_{n-1}]
    /// representing a₀ + a₁·x + ... + a_{n-1}·x^{n-1}
    coeffs: Vec<LatticeBigInt>,
    /// Parameters
    params: PolynomialRingParams,
}

impl PolynomialRing {
    /// Creates a polynomial from coefficients.
    ///
    /// # Arguments
    ///
    /// * `coeffs` - Coefficients (will be reduced mod q and padded to degree n)
    /// * `params` - Ring parameters
    pub fn from_coeffs(coeffs: &[i64], params: &PolynomialRingParams) -> Self {
        let coeffs_bigint: Vec<LatticeBigInt> = coeffs
            .iter()
            .map(|&c| LatticeBigInt::from(c))
            .collect();

        Self::from_bigint_coeffs(&coeffs_bigint, params)
    }

    /// Creates a polynomial from BigInt coefficients.
    pub fn from_bigint_coeffs(coeffs: &[LatticeBigInt], params: &PolynomialRingParams) -> Self {
        // Reduce modulo q
        let mut coeffs = vec_mod_q(coeffs, &params.modulus_bigint);

        // Pad or truncate to degree n
        coeffs.resize(params.degree, LatticeBigInt::from(0));

        Self {
            coeffs,
            params: params.clone(),
        }
    }

    /// Returns the coefficients.
    pub fn coeffs(&self) -> &[LatticeBigInt] {
        &self.coeffs
    }

    /// Returns the parameters.
    pub fn params(&self) -> &PolynomialRingParams {
        &self.params
    }

    /// Returns the zero polynomial.
    pub fn zero(params: &PolynomialRingParams) -> Self {
        Self {
            coeffs: vec![LatticeBigInt::from(0); params.degree],
            params: params.clone(),
        }
    }

    /// Returns the constant polynomial 1.
    pub fn one(params: &PolynomialRingParams) -> Self {
        let mut coeffs = vec![LatticeBigInt::from(0); params.degree];
        coeffs[0] = LatticeBigInt::from(1);
        Self {
            coeffs,
            params: params.clone(),
        }
    }

    /// Generates a random polynomial.
    #[cfg(feature = "std")]
    pub fn random(params: &PolynomialRingParams) -> Self {
        use crate::lattice_crypto::bigint::random_bigint;

        let coeffs: Vec<LatticeBigInt> = (0..params.degree)
            .map(|_| random_bigint(&params.modulus_bigint))
            .collect();

        Self {
            coeffs,
            params: params.clone(),
        }
    }

    /// Generates a polynomial with small coefficients (for error polynomials).
    #[cfg(feature = "std")]
    pub fn random_small(params: &PolynomialRingParams, bound: u64) -> Self {
        use rand::Rng;

        let mut rng = rand::thread_rng();
        let coeffs: Vec<LatticeBigInt> = (0..params.degree)
            .map(|_| {
                let val: i64 = rng.gen_range(-(bound as i64)..=bound as i64);
                LatticeBigInt::from(val)
            })
            .collect();

        Self::from_bigint_coeffs(&coeffs, params)
    }

    /// Adds two polynomials.
    pub fn add(&self, other: &Self) -> Self {
        assert_eq!(
            self.params.degree, other.params.degree,
            "Polynomial degrees must match"
        );
        assert_eq!(
            self.params.modulus, other.params.modulus,
            "Moduli must match"
        );

        let coeffs: Vec<LatticeBigInt> = self
            .coeffs
            .iter()
            .zip(other.coeffs.iter())
            .map(|(a, b)| {
                let sum = a + b;
                &sum % &self.params.modulus_bigint
            })
            .collect();

        Self {
            coeffs,
            params: self.params.clone(),
        }
    }

    /// Subtracts two polynomials.
    pub fn sub(&self, other: &Self) -> Self {
        assert_eq!(
            self.params.degree, other.params.degree,
            "Polynomial degrees must match"
        );

        let coeffs: Vec<LatticeBigInt> = self
            .coeffs
            .iter()
            .zip(other.coeffs.iter())
            .map(|(a, b)| {
                let diff = a - b;
                let mut r = &diff % &self.params.modulus_bigint;
                if r.sign() == num_bigint::Sign::Minus {
                    r += &self.params.modulus_bigint;
                }
                r
            })
            .collect();

        Self {
            coeffs,
            params: self.params.clone(),
        }
    }

    /// Multiplies two polynomials modulo (x^n + 1).
    ///
    /// Uses schoolbook multiplication. For production, use NTT instead.
    pub fn mul(&self, other: &Self) -> Self {
        assert_eq!(
            self.params.degree, other.params.degree,
            "Polynomial degrees must match"
        );

        let n = self.params.degree;
        let mut result = vec![LatticeBigInt::from(0); n];

        // Schoolbook multiplication with reduction mod (x^n + 1)
        // (x^n ≡ -1, so x^{n+k} ≡ -x^k)
        for i in 0..n {
            for j in 0..n {
                let product = &self.coeffs[i] * &other.coeffs[j];
                let idx = i + j;

                if idx < n {
                    result[idx] = &result[idx] + &product;
                } else {
                    // x^n ≡ -1, so x^{n+k} = -x^k
                    result[idx - n] = &result[idx - n] - &product;
                }
            }
        }

        // Reduce modulo q
        let coeffs = vec_mod_q(&result, &self.params.modulus_bigint);

        Self {
            coeffs,
            params: self.params.clone(),
        }
    }

    /// Negates the polynomial.
    pub fn neg(&self) -> Self {
        let coeffs: Vec<LatticeBigInt> = self
            .coeffs
            .iter()
            .map(|c| {
                let neg = -c;
                let mut r = &neg % &self.params.modulus_bigint;
                if r.sign() == num_bigint::Sign::Minus {
                    r += &self.params.modulus_bigint;
                }
                r
            })
            .collect();

        Self {
            coeffs,
            params: self.params.clone(),
        }
    }

    /// Multiplies by a scalar.
    pub fn scalar_mul(&self, scalar: &LatticeBigInt) -> Self {
        let coeffs: Vec<LatticeBigInt> = self
            .coeffs
            .iter()
            .map(|c| {
                let prod = c * scalar;
                &prod % &self.params.modulus_bigint
            })
            .collect();

        Self {
            coeffs,
            params: self.params.clone(),
        }
    }

    /// Computes the infinity norm of the coefficient vector.
    pub fn infinity_norm(&self) -> LatticeBigInt {
        self.coeffs
            .iter()
            .map(|c| c.abs())
            .max()
            .unwrap_or_else(|| LatticeBigInt::from(0))
    }

    /// Checks if all coefficients are small (bounded by bound).
    pub fn is_small(&self, bound: &LatticeBigInt) -> bool {
        self.coeffs.iter().all(|c| c.abs() <= *bound)
    }
}

impl Add for &PolynomialRing {
    type Output = PolynomialRing;

    fn add(self, other: Self) -> Self::Output {
        self.add(other)
    }
}

impl Sub for &PolynomialRing {
    type Output = PolynomialRing;

    fn sub(self, other: Self) -> Self::Output {
        self.sub(other)
    }
}

impl Mul for &PolynomialRing {
    type Output = PolynomialRing;

    fn mul(self, other: Self) -> Self::Output {
        self.mul(other)
    }
}

impl Neg for &PolynomialRing {
    type Output = PolynomialRing;

    fn neg(self) -> Self::Output {
        self.neg()
    }
}

/// Common parameter sets for polynomial rings.
pub mod param_sets {
    use super::PolynomialRingParams;

    /// Kyber-512 parameters: n=256, q=3329
    pub fn kyber_512() -> PolynomialRingParams {
        PolynomialRingParams::new(256, 3329)
    }

    /// Kyber-768 parameters: n=256, q=3329
    pub fn kyber_768() -> PolynomialRingParams {
        PolynomialRingParams::new(256, 3329)
    }

    /// Kyber-1024 parameters: n=256, q=3329
    pub fn kyber_1024() -> PolynomialRingParams {
        PolynomialRingParams::new(256, 3329)
    }

    /// Test parameters with small values
    pub fn test_params() -> PolynomialRingParams {
        PolynomialRingParams::new(8, 17)
    }

    /// LWE test parameters
    pub fn lwe_test() -> PolynomialRingParams {
        PolynomialRingParams::new(4, 97)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polynomial_creation() {
        let params = PolynomialRingParams::new(8, 17);
        let poly = PolynomialRing::from_coeffs(&[1, 2, 3], &params);

        assert_eq!(poly.coeffs()[0], LatticeBigInt::from(1));
        assert_eq!(poly.coeffs()[1], LatticeBigInt::from(2));
        assert_eq!(poly.coeffs()[2], LatticeBigInt::from(3));
        // Rest should be 0
        assert_eq!(poly.coeffs()[3], LatticeBigInt::from(0));
    }

    #[test]
    fn test_polynomial_addition() {
        let params = PolynomialRingParams::new(8, 17);
        let a = PolynomialRing::from_coeffs(&[1, 2, 3], &params);
        let b = PolynomialRing::from_coeffs(&[4, 5, 6], &params);

        let c = a.add(&b);

        assert_eq!(c.coeffs()[0], LatticeBigInt::from(5)); // 1+4
        assert_eq!(c.coeffs()[1], LatticeBigInt::from(7)); // 2+5
        assert_eq!(c.coeffs()[2], LatticeBigInt::from(9)); // 3+6
    }

    #[test]
    fn test_polynomial_multiplication_mod_xn_plus_1() {
        // Test: (1 + 2x) * (3 + 4x) mod (x^4 + 1)
        // = 3 + 4x + 6x + 8x^2
        // = 3 + 10x + 8x^2
        // No wrap-around since degree < 4
        let params = PolynomialRingParams::new(4, 97);
        let a = PolynomialRing::from_coeffs(&[1, 2, 0, 0], &params);
        let b = PolynomialRing::from_coeffs(&[3, 4, 0, 0], &params);

        let c = a.mul(&b);

        assert_eq!(c.coeffs()[0], LatticeBigInt::from(3));
        assert_eq!(c.coeffs()[1], LatticeBigInt::from(10));
        assert_eq!(c.coeffs()[2], LatticeBigInt::from(8));
    }

    #[test]
    fn test_polynomial_multiplication_wrap_around() {
        // Test: x^3 * x^1 = x^4 ≡ -1 mod (x^4 + 1)
        let params = PolynomialRingParams::new(4, 97);
        let a = PolynomialRing::from_coeffs(&[0, 0, 0, 1], &params); // x^3
        let b = PolynomialRing::from_coeffs(&[0, 1, 0, 0], &params); // x

        let c = a.mul(&b);

        // x^4 ≡ -1 ≡ 96 (mod 97)
        assert_eq!(c.coeffs()[0], LatticeBigInt::from(96)); // -1 mod 97
    }

    #[test]
    fn test_ntt_support() {
        // For NTT, we need q ≡ 1 (mod 2n)
        // Example: n=4, q=17 -> 2n=8, 17 % 8 = 1 ✓
        let params = PolynomialRingParams::new(4, 17);
        assert!(params.supports_ntt());

        // Non-NTT friendly: q=10, 10 % 8 = 2 ≠ 1
        let params2 = PolynomialRingParams::new(4, 10);
        assert!(!params2.supports_ntt());
    }
}
