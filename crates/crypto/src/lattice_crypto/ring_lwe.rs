//! Ring-LWE (Ring Learning With Errors) cryptographic scheme.
//!
//! Ring-LWE is a more efficient variant of LWE that operates in polynomial rings.
//! Instead of matrices, it uses multiplication in ℤ_q[x]/(x^n + 1).
//!
//! # Advantages over LWE
//!
//! - Smaller keys: O(n) instead of O(n²)
//! - Faster operations: polynomial multiplication vs matrix multiplication
//! - Used in NIST standards: Kyber (KEM), Dilithium (signatures)
//!
//! # Hardness Assumption
//!
//! Given (a, b = a·s + e) where:
//! - a is a random polynomial in R = ℤ_q[x]/(x^n + 1)
//! - s is a secret polynomial with small coefficients
//! - e is an error polynomial with small coefficients
//! it's hard to recover s.
//!
//! # Example
//!
//! ```
//! use lambdaworks_math::lattice_crypto::{RingLWEParameters, RingLWEScheme};
//!
//! // Kyber-like parameters: n=256, q=3329
//! let params = RingLWEParameters::kyber_512();
//! let mut ring_lwe = RingLWEScheme::new(params);
//!
//! #[cfg(feature = "std")]
//! {
//!     let (pk, sk) = ring_lwe.generate_keys();
//!
//!     let message = 1;
//!     let ct = ring_lwe.encrypt(&pk, message);
//!
//!     let decrypted = ring_lwe.decrypt(&sk, &ct);
//!     assert_eq!(message, decrypted);
//! }
//! ```

use crate::lattice_crypto::{
    polynomial_ring::{PolynomialRing, PolynomialRingParams},
    LatticeBigInt,
};
use num_traits::ToPrimitive;

/// Parameters for Ring-LWE.
#[derive(Debug, Clone, PartialEq)]
pub struct RingLWEParameters {
    /// Polynomial ring parameters
    ring_params: PolynomialRingParams,
    /// Standard deviation for error distribution
    sigma: f64,
    /// Error bound (maximum coefficient of error polynomials)
    eta: u64,
}

impl RingLWEParameters {
    /// Creates new Ring-LWE parameters.
    ///
    /// # Arguments
    ///
    /// * `ring_params` - Polynomial ring parameters
    /// * `sigma` - Standard deviation for error
    /// * `eta` - Error bound for small polynomials
    pub fn new(ring_params: PolynomialRingParams, sigma: f64, eta: u64) -> Self {
        assert!(sigma > 0.0, "Sigma must be positive");
        
        Self {
            ring_params,
            sigma,
            eta,
        }
    }

    /// Returns ring parameters.
    pub fn ring_params(&self) -> &PolynomialRingParams {
        &self.ring_params
    }

    /// Returns sigma.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns eta.
    pub fn eta(&self) -> u64 {
        self.eta
    }

    /// Returns degree n.
    pub fn n(&self) -> usize {
        self.ring_params.degree()
    }

    /// Returns modulus q.
    pub fn q(&self) -> u64 {
        self.ring_params.modulus()
    }

    /// Kyber-512 parameters.
    pub fn kyber_512() -> Self {
        Self::new(
            PolynomialRingParams::new(256, 3329),
            1.0, // Kyber uses centered binomial distribution, approximated here
            3,   // Small coefficients {-3, ..., 3}
        )
    }

    /// Kyber-768 parameters.
    pub fn kyber_768() -> Self {
        Self::new(
            PolynomialRingParams::new(256, 3329),
            1.0,
            2,
        )
    }

    /// Kyber-1024 parameters.
    pub fn kyber_1024() -> Self {
        Self::new(
            PolynomialRingParams::new(256, 3329),
            1.0,
            2,
        )
    }

    /// Toy parameters for testing.
    pub fn toy() -> Self {
        Self::new(
            PolynomialRingParams::new(16, 97),
            3.0,
            3,
        )
    }

    /// Test parameters with small values.
    pub fn test() -> Self {
        Self::new(
            PolynomialRingParams::new(8, 17),
            3.0,
            2,
        )
    }
}

/// Secret key for Ring-LWE.
#[derive(Debug, Clone, PartialEq)]
pub struct RingLWESecretKey {
    /// Secret polynomial s with small coefficients
    s: PolynomialRing,
}

impl RingLWESecretKey {
    /// Creates a secret key.
    pub fn new(s: PolynomialRing) -> Self {
        Self { s }
    }

    /// Returns secret polynomial.
    pub fn s(&self) -> &PolynomialRing {
        &self.s
    }
}

/// Public key for Ring-LWE.
#[derive(Debug, Clone, PartialEq)]
pub struct RingLWEPublicKey {
    /// Random polynomial a
    a: PolynomialRing,
    /// b = a·s + e
    b: PolynomialRing,
}

impl RingLWEPublicKey {
    /// Creates a public key.
    pub fn new(a: PolynomialRing, b: PolynomialRing) -> Self {
        Self { a, b }
    }

    /// Returns a.
    pub fn a(&self) -> &PolynomialRing {
        &self.a
    }

    /// Returns b.
    pub fn b(&self) -> &PolynomialRing {
        &self.b
    }
}

/// Ciphertext for Ring-LWE encryption.
#[derive(Debug, Clone, PartialEq)]
pub struct RingLWECiphertext {
    /// u = a·r + e₁
    u: PolynomialRing,
    /// v = b·r + e₂ + encode(message)
    v: PolynomialRing,
}

impl RingLWECiphertext {
    /// Creates a ciphertext.
    pub fn new(u: PolynomialRing, v: PolynomialRing) -> Self {
        Self { u, v }
    }

    /// Returns u.
    pub fn u(&self) -> &PolynomialRing {
        &self.u
    }

    /// Returns v.
    pub fn v(&self) -> &PolynomialRing {
        &self.v
    }
}

/// Ring-LWE encryption scheme.
pub struct RingLWEScheme {
    params: RingLWEParameters,
}

impl RingLWEScheme {
    /// Creates a new Ring-LWE scheme.
    pub fn new(params: RingLWEParameters) -> Self {
        Self { params }
    }

    /// Generates a key pair.
    ///
    /// # Returns
    ///
    /// (public_key, secret_key)
    #[cfg(feature = "std")]
    pub fn generate_keys(&mut self) -> (RingLWEPublicKey, RingLWESecretKey) {
        let params = &self.params.ring_params;

        // Sample random a ∈ R_q
        let a = PolynomialRing::random(params);

        // Sample secret s with small coefficients
        let s = PolynomialRing::random_small(params, self.params.eta);

        // Sample error e with small coefficients
        let e = PolynomialRing::random_small(params, self.params.eta);

        // Compute b = a·s + e
        let b = a.mul(&s).add(&e);

        let pk = RingLWEPublicKey::new(a, b);
        let sk = RingLWESecretKey::new(s);

        (pk, sk)
    }

    /// Encodes a message bit into a polynomial.
    ///
    /// Encoding: 0 → 0, 1 → q/2 in all coefficients
    fn encode_message(&self, message: u8) -> PolynomialRing {
        assert!(message == 0 || message == 1, "Message must be 0 or 1");

        if message == 0 {
            PolynomialRing::zero(&self.params.ring_params)
        } else {
            let q_div_2 = (self.params.q() / 2) as i64;
            let coeffs = vec![q_div_2; self.params.n()];
            PolynomialRing::from_coeffs(&coeffs, &self.params.ring_params)
        }
    }

    /// Decodes a polynomial to a message bit.
    fn decode_polynomial(&self, poly: &PolynomialRing) -> u8 {
        let q = self.params.q();
        let q_div_2 = (q / 2) as i64;
        let q_i64 = q as i64;

        // Use the constant coefficient for decoding
        // Normalize to [0, q)
        let q_big = LatticeBigInt::from(q);
        let coeff = &poly.coeffs()[0];
        let mut val_mod = coeff % &q_big;
        if val_mod.sign() == num_bigint::Sign::Minus {
            val_mod += &q_big;
        }
        let val_i64 = val_mod.to_i64().unwrap_or(0);
        
        // Calculate distance to 0 (considering circular distance)
        let dist_to_0 = val_i64.min(q_i64 - val_i64);
        
        // Calculate distance to q/2
        let dist_to_q_2 = (val_i64 - q_div_2).abs();
        
        if dist_to_0 < dist_to_q_2 {
            0
        } else {
            1
        }
    }

    /// Encrypts a message bit.
    #[cfg(feature = "std")]
    pub fn encrypt(&self, pk: &RingLWEPublicKey, message: u8) -> RingLWECiphertext {
        let params = &self.params.ring_params;

        // Sample random r with small coefficients
        let r = PolynomialRing::random_small(params, self.params.eta);

        // Sample error polynomials e₁, e₂
        let e1 = PolynomialRing::random_small(params, self.params.eta);
        let e2 = PolynomialRing::random_small(params, self.params.eta);

        // Compute u = a·r + e₁
        let u = pk.a.mul(&r).add(&e1);

        // Compute v = b·r + e₂ + encode(message)
        let encoded = self.encode_message(message);
        let v = pk.b.mul(&r).add(&e2).add(&encoded);

        RingLWECiphertext::new(u, v)
    }

    /// Decrypts a ciphertext.
    pub fn decrypt(&self, sk: &RingLWESecretKey, ciphertext: &RingLWECiphertext) -> u8 {
        // Compute v - u·s
        // = (b·r + e₂ + m) - (a·r + e₁)·s
        // = (a·s + e)·r + e₂ + m - a·r·s - e₁·s
        // = e·r + e₂ - e₁·s + m
        // ≈ m (if errors are small enough)

        let us = ciphertext.u.mul(&sk.s);
        let diff = ciphertext.v.sub(&us);

        self.decode_polynomial(&diff)
    }

    /// Homomorphic addition of ciphertexts.
    ///
    /// For bits: enc(0) + enc(0) = enc(0)
    ///          enc(0) + enc(1) = enc(1)
    ///          enc(1) + enc(1) = enc(0) with increased noise
    pub fn add_ciphertexts(
        &self,
        ct1: &RingLWECiphertext,
        ct2: &RingLWECiphertext,
    ) -> RingLWECiphertext {
        let u = ct1.u.add(&ct2.u);
        let v = ct1.v.add(&ct2.v);

        RingLWECiphertext::new(u, v)
    }

    /// Homomorphic multiplication by a constant bit.
    ///
    /// If bit = 0: returns encryption of 0
    /// If bit = 1: returns original ciphertext
    pub fn scalar_mul(&self, ct: &RingLWECiphertext, bit: u8) -> RingLWECiphertext {
        if bit == 0 {
            RingLWECiphertext::new(
                PolynomialRing::zero(&self.params.ring_params),
                PolynomialRing::zero(&self.params.ring_params),
            )
        } else {
            ct.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ring_lwe_params() {
        let params = RingLWEParameters::kyber_512();
        assert_eq!(params.n(), 256);
        assert_eq!(params.q(), 3329);
    }

    #[test]
    fn test_message_encoding() {
        let params = RingLWEParameters::test();
        let scheme = RingLWEScheme::new(params);

        let encoded_0 = scheme.encode_message(0);
        let encoded_1 = scheme.encode_message(1);

        // Encoded 0 should be all zeros
        assert!(encoded_0.coeffs().iter().all(|c| c == &crate::lattice_crypto::LatticeBigInt::from(0)));

        // Encoded 1 should be q/2 in all coefficients
        let expected = (17 / 2) as i64;
        assert!(encoded_1.coeffs().iter().all(|c| c == &crate::lattice_crypto::LatticeBigInt::from(expected)));
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_ring_lwe_encryption_decryption() {
        // Use conservative parameters for reliable encryption/decryption
        let ring_params = PolynomialRingParams::new(16, 97);
        let params = RingLWEParameters::new(ring_params, 1.0, 1);
        let mut scheme = RingLWEScheme::new(params);

        let (pk, sk) = scheme.generate_keys();

        // Test bit 0
        let ct0 = scheme.encrypt(&pk, 0);
        let decrypted_0 = scheme.decrypt(&sk, &ct0);
        assert_eq!(decrypted_0, 0, "Decryption of 0 failed");

        // Test bit 1
        let ct1 = scheme.encrypt(&pk, 1);
        let decrypted_1 = scheme.decrypt(&sk, &ct1);
        assert_eq!(decrypted_1, 1, "Decryption of 1 failed");
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_ring_lwe_homomorphic_add() {
        // Use larger parameters for homomorphic operations due to noise growth
        let ring_params = PolynomialRingParams::new(32, 257);
        let params = RingLWEParameters::new(ring_params, 1.0, 1);
        let mut scheme = RingLWEScheme::new(params);

        let (pk, sk) = scheme.generate_keys();

        // 0 + 0 = 0
        let ct0_1 = scheme.encrypt(&pk, 0);
        let ct0_2 = scheme.encrypt(&pk, 0);
        let ct_sum_0 = scheme.add_ciphertexts(&ct0_1, &ct0_2);
        assert_eq!(scheme.decrypt(&sk, &ct_sum_0), 0);

        // 0 + 1 = 1
        let ct0 = scheme.encrypt(&pk, 0);
        let ct1 = scheme.encrypt(&pk, 1);
        let ct_sum_1 = scheme.add_ciphertexts(&ct0, &ct1);
        assert_eq!(scheme.decrypt(&sk, &ct_sum_1), 1);

        // 1 + 1 = 0 (XOR, but noise might be too high)
        // With conservative parameters (small eta=1), this should work
        let ct1_1 = scheme.encrypt(&pk, 1);
        let ct1_2 = scheme.encrypt(&pk, 1);
        let ct_sum_xor = scheme.add_ciphertexts(&ct1_1, &ct1_2);
        assert_eq!(scheme.decrypt(&sk, &ct_sum_xor), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_ring_lwe_multiple_encryptions() {
        // Test multiple encryptions to ensure consistency
        // Use test params with small error for reliability
        let ring_params = PolynomialRingParams::new(16, 97);
        let params = RingLWEParameters::new(ring_params, 1.0, 1);
        let mut scheme = RingLWEScheme::new(params);

        let (pk, sk) = scheme.generate_keys();

        // Encrypt and decrypt multiple times
        for _ in 0..5 {
            let ct0 = scheme.encrypt(&pk, 0);
            assert_eq!(scheme.decrypt(&sk, &ct0), 0);

            let ct1 = scheme.encrypt(&pk, 1);
            assert_eq!(scheme.decrypt(&sk, &ct1), 1);
        }
    }
}
