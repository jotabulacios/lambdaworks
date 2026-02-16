//! Learning With Errors (LWE) cryptographic scheme.
//!
//! LWE is the foundation of many post-quantum cryptographic schemes.
//! The hardness assumption: given (A, b = A·s + e mod q), where:
//! - A is a public random matrix
//! - s is a secret vector
//! - e is a small error vector
//! it's hard to recover s.
//!
//! # Security
//!
//! LWE is believed to be secure against quantum computers because:
//! - It's as hard as worst-case lattice problems (SVP, CVP)
//! - No known quantum algorithm solves these efficiently
//!
//! # Parameters
//!
//! - n: dimension (secret vector length)
//! - m: number of samples (rows in A)
//! - q: modulus
//! - σ: error distribution standard deviation
//!
//! # Example
//!
//! ```
//! use lambdaworks_math::lattice_crypto::{LWEParameters, LWEScheme};
//!
//! // LWE with n=256, q=3329, σ=3.0
//! let params = LWEParameters::new(256, 3329, 3.0);
//! let mut lwe = LWEScheme::new(params);
//!
//! #[cfg(feature = "std")]
//! {
//!     // Generate keys
//!     let (pk, sk) = lwe.generate_keys();
//!
//!     // Encrypt a message bit
//!     let message = 1;
//!     let ciphertext = lwe.encrypt(&pk, message);
//!
//!     // Decrypt
//!     let decrypted = lwe.decrypt(&sk, &ciphertext);
//!     assert_eq!(message, decrypted);
//! }
//! ```

use crate::lattice_crypto::{
    bigint::LatticeBigInt,
    discrete_gaussian::DiscreteGaussian,
};
use num_traits::ToPrimitive;
use alloc::vec::Vec;

/// Parameters for the LWE scheme.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LWEParameters {
    /// Dimension n (length of secret vector)
    n: usize,
    /// Number of samples m (rows in public matrix A)
    /// Typically m = n or slightly larger
    m: usize,
    /// Modulus q
    q: u64,
    /// Standard deviation for error distribution
    sigma: f64,
}

impl LWEParameters {
    /// Creates new LWE parameters.
    ///
    /// # Arguments
    ///
    /// * `n` - Dimension (secret vector length)
    /// * `q` - Modulus
    /// * `sigma` - Standard deviation for error
    ///
    /// # Example
    ///
    /// ```
    /// use lambdaworks_math::lattice_crypto::LWEParameters;
    ///
    /// let params = LWEParameters::new(256, 3329, 3.0);
    /// assert_eq!(params.n(), 256);
    /// assert_eq!(params.q(), 3329);
    /// ```
    pub fn new(n: usize, q: u64, sigma: f64) -> Self {
        assert!(n > 0, "Dimension must be positive");
        assert!(q > 2, "Modulus must be greater than 2");
        assert!(sigma > 0.0, "Sigma must be positive");

        Self { n, m: n, q, sigma }
    }

    /// Creates parameters with custom m (number of samples).
    pub fn with_m(n: usize, m: usize, q: u64, sigma: f64) -> Self {
        assert!(m >= n, "Number of samples m must be at least n");
        
        let mut params = Self::new(n, q, sigma);
        params.m = m;
        params
    }

    /// Returns dimension n.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Returns number of samples m.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Returns modulus q.
    pub fn q(&self) -> u64 {
        self.q
    }

    /// Returns sigma.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns q/4 (used for message encoding).
    pub fn q_div_4(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.q / 4)
    }

    /// Returns q/2 (used for message encoding).
    pub fn q_div_2(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.q / 2)
    }
}

/// Secret key for LWE.
#[derive(Debug, Clone, PartialEq)]
pub struct LWESecretKey {
    /// Secret vector s ∈ ℤ_q^n
    s: Vec<LatticeBigInt>,
}

impl LWESecretKey {
    /// Creates a secret key from a vector.
    pub fn new(s: Vec<LatticeBigInt>) -> Self {
        Self { s }
    }

    /// Returns the secret vector.
    pub fn s(&self) -> &[LatticeBigInt] {
        &self.s
    }
}

/// Public key for LWE.
#[derive(Debug, Clone, PartialEq)]
pub struct LWEPublicKey {
    /// Public matrix A ∈ ℤ_q^{m×n}
    a: Vec<Vec<LatticeBigInt>>,
    /// Public vector b = A·s + e ∈ ℤ_q^m
    b: Vec<LatticeBigInt>,
}

impl LWEPublicKey {
    /// Creates a public key.
    pub fn new(a: Vec<Vec<LatticeBigInt>>, b: Vec<LatticeBigInt>) -> Self {
        Self { a, b }
    }

    /// Returns matrix A.
    pub fn a(&self) -> &[Vec<LatticeBigInt>] {
        &self.a
    }

    /// Returns vector b.
    pub fn b(&self) -> &[LatticeBigInt] {
        &self.b
    }
}

/// Ciphertext for LWE encryption.
#[derive(Debug, Clone, PartialEq)]
pub struct LWECiphertext {
    /// u = A^T · r (where r is random vector)
    u: Vec<LatticeBigInt>,
    /// v = b^T · r + encode(message)
    v: LatticeBigInt,
}

impl LWECiphertext {
    /// Creates a ciphertext.
    pub fn new(u: Vec<LatticeBigInt>, v: LatticeBigInt) -> Self {
        Self { u, v }
    }

    /// Returns u.
    pub fn u(&self) -> &[LatticeBigInt] {
        &self.u
    }

    /// Returns v.
    pub fn v(&self) -> &LatticeBigInt {
        &self.v
    }
}

/// LWE encryption scheme.
pub struct LWEScheme {
    params: LWEParameters,
    gaussian: DiscreteGaussian,
}

impl LWEScheme {
    /// Creates a new LWE scheme.
    pub fn new(params: LWEParameters) -> Self {
        let gaussian = DiscreteGaussian::new(params.sigma);
        Self { params, gaussian }
    }

    /// Generates a key pair.
    ///
    /// # Returns
    ///
    /// (public_key, secret_key)
    #[cfg(feature = "std")]
    pub fn generate_keys(&mut self) -> (LWEPublicKey, LWESecretKey) {
        use crate::lattice_crypto::bigint::random_bigint;
        
        let q_big = LatticeBigInt::from(self.params.q);
        
        // Generate random secret s ∈ ℤ_q^n
        let s: Vec<LatticeBigInt> = (0..self.params.n)
            .map(|_| random_bigint(&q_big))
            .collect();

        // Generate random matrix A ∈ ℤ_q^{m×n}
        let a: Vec<Vec<LatticeBigInt>> = (0..self.params.m)
            .map(|_| {
                (0..self.params.n)
                    .map(|_| random_bigint(&q_big))
                    .collect()
            })
            .collect();

        // Generate error vector e from Gaussian distribution
        let e: Vec<LatticeBigInt> = self
            .gaussian
            .sample_vector(self.params.m)
            .into_iter()
            .map(LatticeBigInt::from)
            .collect();

        // Compute b = A·s + e (mod q)
        let b: Vec<LatticeBigInt> = a
            .iter()
            .zip(e.iter())
            .map(|(row, error)| {
                let dot_product: LatticeBigInt = row
                    .iter()
                    .zip(s.iter())
                    .map(|(a_ij, s_j)| a_ij * s_j)
                    .sum();
                let sum = &dot_product + error;
                &sum % &q_big
            })
            .collect();

        let pk = LWEPublicKey::new(a, b);
        let sk = LWESecretKey::new(s);

        (pk, sk)
    }

    /// Encodes a message bit (0 or 1) to a field element.
    ///
    /// Encoding: 0 → 0, 1 → q/2
    fn encode_message(&self, message: u8) -> LatticeBigInt {
        assert!(message == 0 || message == 1, "Message must be 0 or 1");
        
        if message == 0 {
            LatticeBigInt::from(0)
        } else {
            self.params.q_div_2()
        }
    }

    /// Decodes a field element to a message bit.
    ///
    /// If value is closer to 0 → 0
    /// If value is closer to q/2 → 1
    fn decode_value(&self, value: &LatticeBigInt) -> u8 {
        let q = self.params.q;
        let q_div_2 = (q / 2) as i64;
        let q_i64 = q as i64;

        // Normalize to [0, q)
        let q_big = LatticeBigInt::from(q);
        let mut val_mod = value % &q_big;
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
    ///
    /// # Arguments
    ///
    /// * `pk` - Public key
    /// * `message` - Message bit (0 or 1)
    ///
    /// # Returns
    ///
    /// Ciphertext (u, v)
    #[cfg(feature = "std")]
    pub fn encrypt(&self, pk: &LWEPublicKey, message: u8) -> LWECiphertext {
        use rand::Rng;
        
        assert!(message == 0 || message == 1, "Message must be 0 or 1");
        
        let q_big = LatticeBigInt::from(self.params.q);
        let mut rng = rand::thread_rng();

        // Sample random binary vector r ∈ {0,1}^m
        let r: Vec<u8> = (0..self.params.m)
            .map(|_| rng.gen_range(0..2))
            .collect();

        // Compute u = A^T · r (mod q)
        let mut u: Vec<LatticeBigInt> = vec![LatticeBigInt::from(0); self.params.n];
        for (i, row) in pk.a.iter().enumerate() {
            if r[i] == 1 {
                for (j, &ref a_ij) in row.iter().enumerate() {
                    u[j] = (&u[j] + a_ij) % &q_big;
                }
            }
        }

        // Compute v = b^T · r + encode(message) (mod q)
        let b_dot_r: LatticeBigInt = pk
            .b
            .iter()
            .zip(r.iter())
            .map(|(b_i, r_i): (&LatticeBigInt, &u8)| {
                if *r_i == 1 { b_i.clone() } else { LatticeBigInt::from(0) }
            })
            .sum();
        
        let encoded = self.encode_message(message);
        let v = (&b_dot_r + encoded) % &q_big;

        LWECiphertext::new(u, v)
    }

    /// Decrypts a ciphertext.
    ///
    /// # Arguments
    ///
    /// * `sk` - Secret key
    /// * `ciphertext` - Ciphertext to decrypt
    ///
    /// # Returns
    ///
    /// Decrypted message bit (0 or 1)
    pub fn decrypt(&self, sk: &LWESecretKey, ciphertext: &LWECiphertext) -> u8 {
        let q_big = LatticeBigInt::from(self.params.q);

        // Compute s^T · u (mod q)
        let s_dot_u: LatticeBigInt = sk
            .s
            .iter()
            .zip(ciphertext.u.iter())
            .map(|(s_i, u_i)| s_i * u_i)
            .sum();

        // Compute v - s^T · u (mod q)
        let mut diff = (&ciphertext.v - &s_dot_u) % &q_big;
        if diff.sign() == num_bigint::Sign::Minus {
            diff += &q_big;
        }

        // Decode
        self.decode_value(&diff)
    }

    /// Homomorphic addition of ciphertexts.
    ///
    /// Given enc(m1) and enc(m2), returns enc(m1 XOR m2) for bits.
    /// Note: This is a simplified version; real FHE uses more sophisticated techniques.
    pub fn add_ciphertexts(
        &self,
        ct1: &LWECiphertext,
        ct2: &LWECiphertext,
    ) -> LWECiphertext {
        let q_big = LatticeBigInt::from(self.params.q);

        let u: Vec<LatticeBigInt> = ct1
            .u
            .iter()
            .zip(ct2.u.iter())
            .map(|(a, b)| {
                let sum = a + b;
                &sum % &q_big
            })
            .collect();

        let v = (&ct1.v + &ct2.v) % &q_big;

        LWECiphertext::new(u, v)
    }
}

/// Parameter sets for common security levels.
pub mod param_sets {
    use super::LWEParameters;

    /// Toy parameters for testing (not secure!)
    pub fn toy() -> LWEParameters {
        LWEParameters::new(16, 97, 3.0)
    }

    /// Small parameters (low security)
    pub fn small() -> LWEParameters {
        LWEParameters::new(128, 3329, 3.0)
    }

    /// Medium security (n=256)
    pub fn medium() -> LWEParameters {
        LWEParameters::new(256, 3329, 3.0)
    }

    /// High security (n=512)
    pub fn high() -> LWEParameters {
        LWEParameters::new(512, 7681, 3.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lwe_params() {
        let params = LWEParameters::new(256, 3329, 3.0);
        assert_eq!(params.n(), 256);
        assert_eq!(params.q(), 3329);
        assert_eq!(params.sigma(), 3.0);
    }

    #[test]
    fn test_message_encoding() {
        let params = LWEParameters::new(256, 3329, 3.0);
        let lwe = LWEScheme::new(params);

        let encoded_0 = lwe.encode_message(0);
        let encoded_1 = lwe.encode_message(1);

        assert_eq!(encoded_0, LatticeBigInt::from(0));
        assert_eq!(encoded_1, LatticeBigInt::from(3329 / 2));
    }

    #[test]
    fn test_message_decoding() {
        let params = LWEParameters::new(256, 3329, 3.0);
        let lwe = LWEScheme::new(params);

        // Values close to 0 should decode to 0
        assert_eq!(lwe.decode_value(&LatticeBigInt::from(0)), 0);
        assert_eq!(lwe.decode_value(&LatticeBigInt::from(100)), 0);

        // Values close to q/2 should decode to 1
        let q_div_2 = 3329 / 2; // 1664
        assert_eq!(lwe.decode_value(&LatticeBigInt::from(q_div_2)), 1);
        assert_eq!(lwe.decode_value(&LatticeBigInt::from(q_div_2 + 100)), 1);
        assert_eq!(lwe.decode_value(&LatticeBigInt::from(q_div_2 - 100)), 1);
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_lwe_encryption_decryption() {
        let params = LWEParameters::new(64, 257, 3.0); // Small params for testing
        let mut lwe = LWEScheme::new(params);

        let (pk, sk) = lwe.generate_keys();

        // Test encrypt/decrypt for bit 0
        let ct0 = lwe.encrypt(&pk, 0);
        let decrypted_0 = lwe.decrypt(&sk, &ct0);
        assert_eq!(decrypted_0, 0, "Decryption of 0 failed");

        // Test encrypt/decrypt for bit 1
        let ct1 = lwe.encrypt(&pk, 1);
        let decrypted_1 = lwe.decrypt(&sk, &ct1);
        assert_eq!(decrypted_1, 1, "Decryption of 1 failed");
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_lwe_homomorphic_add() {
        let params = LWEParameters::new(64, 257, 3.0);
        let mut lwe = LWEScheme::new(params);

        let (pk, sk) = lwe.generate_keys();

        // Encrypt two 1s
        let ct1 = lwe.encrypt(&pk, 1);
        let ct2 = lwe.encrypt(&pk, 1);

        // Add ciphertexts
        let ct_sum = lwe.add_ciphertexts(&ct1, &ct2);

        // Decrypt (should be 0 because 1 XOR 1 = 0)
        let decrypted = lwe.decrypt(&sk, &ct_sum);
        
        // Note: With small noise, this should work, but noise grows with operations
        // For bits, addition is XOR (mod 2)
        assert_eq!(decrypted, 0, "Homomorphic addition failed");
    }
}
