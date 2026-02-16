//! Dilithium parameter sets.
//!
//! Dilithium is a digital signature scheme based on the Module-LWE problem.
//! It provides quantum-resistant signatures.
//!
//! # Parameter Sets
//!
//! | Variant | n (rank) | k | l | q | d | α | β | γ1 | γ2 | τ |
//! |---------|----------|---|---|---|----|----|----|----|----|---|
//! | Dilithium2 | 256 | 4 | 2 | 8380417 | 23 | 4 | 78 | 2^17 | (q-1)/8 | 39 |
//! | Dilithium3 | 256 | 6 | 3 | 8380417 | 23 | 6 | 196 | 2^19 | (q-1)/8 | 49 |
//! | Dilithium5 | 256 | 8 | 4 | 8380417 | 23 | 8 | 120 | 2^19 | (q-1)/8 | 60 |

use crate::lattice_crypto::bigint::LatticeBigInt;

/// Dilithium parameter set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DilithiumParams {
    /// Rank n (dimension of the module)
    pub n: usize,
    /// Number of polynomials k in the public key
    pub k: usize,
    /// Number of polynomials l in the signature
    pub l: usize,
    /// Modulus q
    pub q: u64,
    /// Parameter d (bit length of public key compression)
    pub d: u32,
    /// Parameter α
    pub alpha: u32,
    /// Parameter β (bound for challenge polynomial)
    pub beta: u64,
    /// Parameter γ1 (bound for y polynomial)
    pub gamma1: u64,
    /// Parameter γ2 (bound for w polynomial)
    pub gamma2: u64,
    /// Parameter τ (Hamming weight of challenge)
    pub tau: u32,
    /// Dilithium security level (2, 3, or 5)
    pub security_level: u32,
}

impl DilithiumParams {
    /// Creates Dilithium2 parameters.
    pub fn dilithium2() -> Self {
        Self {
            n: 256,
            k: 4,
            l: 2,
            q: 8380417,
            d: 23,
            alpha: 4,
            beta: 78,
            gamma1: 1 << 17,    // 131072
            gamma2: (8380417 - 1) / 8,  // 1048320
            tau: 39,
            security_level: 2,
        }
    }

    /// Creates Dilithium3 parameters.
    pub fn dilithium3() -> Self {
        Self {
            n: 256,
            k: 6,
            l: 3,
            q: 8380417,
            d: 23,
            alpha: 6,
            beta: 196,
            gamma1: 1 << 19,    // 524288
            gamma2: (8380417 - 1) / 8,  // 1048320
            tau: 49,
            security_level: 3,
        }
    }

    /// Creates Dilithium5 parameters.
    pub fn dilithium5() -> Self {
        Self {
            n: 256,
            k: 8,
            l: 4,
            q: 8380417,
            d: 23,
            alpha: 8,
            beta: 120,
            gamma1: 1 << 19,    // 524288
            gamma2: (8380417 - 1) / 8,  // 1048320
            tau: 60,
            security_level: 5,
        }
    }

    /// Returns q as BigInt.
    pub fn q_bigint(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.q)
    }

    /// Returns γ1 as BigInt.
    pub fn gamma1_bigint(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.gamma1)
    }

    /// Returns γ2 as BigInt.
    pub fn gamma2_bigint(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.gamma2)
    }

    /// Returns β as BigInt.
    pub fn beta_bigint(&self) -> LatticeBigInt {
        LatticeBigInt::from(self.beta)
    }

    /// Returns the public key size in bytes.
    pub fn public_key_size(&self) -> usize {
        // k * n * (q / 2^d) / 8
        // Compressed: k * n * d / 8
        self.k * self.n * self.d as usize / 8
    }

    /// Returns the signature size in bytes.
    pub fn signature_size(&self) -> usize {
        // z (l * n) + h (k * n / 8) + c (~32 bytes for challenge)
        // z: l * n * 32 / 8 = l * n * 4 bytes
        // h: k * n / 8 bytes
        // c: 32 bytes
        self.l * self.n * 4 + self.k * self.n / 8 + 32
    }
}

/// Default parameters (Dilithium2).
impl Default for DilithiumParams {
    fn default() -> Self {
        Self::dilithium2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dilithium2_params() {
        let params = DilithiumParams::dilithium2();
        assert_eq!(params.n, 256);
        assert_eq!(params.k, 4);
        assert_eq!(params.l, 2);
        assert_eq!(params.q, 8380417);
        assert_eq!(params.security_level, 2);
    }

    #[test]
    fn test_dilithium3_params() {
        let params = DilithiumParams::dilithium3();
        assert_eq!(params.k, 6);
        assert_eq!(params.l, 3);
        assert_eq!(params.security_level, 3);
    }

    #[test]
    fn test_dilithium5_params() {
        let params = DilithiumParams::dilithium5();
        assert_eq!(params.k, 8);
        assert_eq!(params.l, 4);
        assert_eq!(params.security_level, 5);
    }

    #[test]
    fn test_signature_sizes() {
        let d2 = DilithiumParams::dilithium2();
        let d3 = DilithiumParams::dilithium3();
        let d5 = DilithiumParams::dilithium5();

        // Dilithium2: ~2420 bytes
        assert!(d2.signature_size() > 2000 && d2.signature_size() < 3000);
        
        // Dilithium3: ~3300 bytes  
        assert!(d3.signature_size() > 3000 && d3.signature_size() < 4000);
        
        // Dilithium5: ~4600 bytes
        assert!(d5.signature_size() > 4000 && d5.signature_size() < 5000);
    }
}
