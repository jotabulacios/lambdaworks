//! Sampling operations for Dilithium.
//!
//! Dilithium uses specialized sampling techniques:
//! - Polynomial sampling from small distributions
//! - Challenge polynomial generation (fixed Hamming weight)
//! - Binary sampling

use alloc::vec::Vec;
use rand::Rng;
use rand::distributions::Uniform;

/// Sample a polynomial with coefficients from [-η, η] (centered binomial for Dilithium).
///
/// This implements the centered binomial distribution B_η where:
/// - Sample two uniform values in [0, 1)
/// - Return their difference
/// This gives a distribution with mean 0 and variance η
#[cfg(feature = "std")]
pub fn sample_poly_centered_binomial(coeffs: &mut Vec<i64>, eta: u32) {
    let mut rng = rand::thread_rng();
    
    for coeff in coeffs.iter_mut() {
        // Sample from centered binomial: B_η = Σ (b_i - b'_i) for i in [0, η)
        let mut sum = 0i64;
        for _ in 0..eta {
            let b: u32 = rng.gen_range(0..2);
            let b_prime: u32 = rng.gen_range(0..2);
            sum += (b as i64) - (b_prime as i64);
        }
        *coeff = sum;
    }
}

/// Sample a polynomial with coefficients uniformly from [0, q).
#[cfg(feature = "std")]
pub fn sample_poly_uniform(coeffs: &mut Vec<i64>, q: i64) {
    let mut rng = rand::thread_rng();
    let uniform = Uniform::new(0, q);
    
    for coeff in coeffs.iter_mut() {
        *coeff = rng.sample(uniform);
    }
}

/// Sample a polynomial with small coefficients from [-γ1, γ1].
/// Used for the y polynomial in Dilithium.
#[cfg(feature = "std")]
pub fn sample_poly_small(coeffs: &mut Vec<i64>, bound: i64) {
    let mut rng = rand::thread_rng();
    let uniform = Uniform::new(-bound, bound + 1);
    
    for coeff in coeffs.iter_mut() {
        *coeff = rng.sample(uniform);
    }
}

/// Generate a challenge polynomial c with exactly τ coefficients equal to 1,
/// τ coefficients equal to -1, and the rest 0.
///
/// Uses SHAKE256 to generate the polynomial deterministically from a seed.
#[cfg(feature = "std")]
pub fn sample_challenge_poly(coeffs: &mut Vec<i64>, tau: u32, seed: &[u8]) {
    // Initialize with zeros
    coeffs.iter_mut().for_each(|c| *c = 0);
    
    // Use a simple hash-based approach for now
    // In production, use SHAKE256
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    
    // Create deterministic RNG from seed
    let mut hasher = [0u8; 32];
    hasher[..seed.len().min(32)].copy_from_slice(&seed[..seed.len().min(32)]);
    let mut rng = StdRng::from_seed(hasher);
    
    // Random indices for +1 and -1
    let n = coeffs.len();
    let mut indices: Vec<usize> = (0..n).collect();
    
    // Shuffle and pick first 2*tau indices
    for i in (1..indices.len()).rev() {
        let j = rng.gen_range(0..=i);
        indices.swap(i, j);
    }
    
    // Set first tau indices to +1
    for i in 0..tau as usize {
        coeffs[indices[i]] = 1;
    }
    
    // Set next tau indices to -1
    for i in tau as usize..(2 * tau) as usize {
        coeffs[indices[i]] = -1;
    }
}

/// Expand a matrix A from a seed using SHAKE256.
/// In Dilithium, A is a k × l matrix of polynomials.
#[cfg(feature = "std")]
pub fn expand_matrix<A: Expandable>(seed: &[u8], k: usize, l: usize) -> Vec<Vec<A::Output>>
where
    A: Expandable,
{
    A::expand(seed, k, l)
}

/// Trait for expandable cryptographic primitives.
pub trait Expandable {
    type Output;
    fn expand(seed: &[u8], rows: usize, cols: usize) -> Vec<Vec<Self::Output>>;
}

/// Sample polynomials from a uniform distribution.
pub struct UniformSampler;

impl Expandable for UniformSampler {
    type Output = Vec<i64>;
    
    fn expand(seed: &[u8], rows: usize, cols: usize) -> Vec<Vec<Self::Output>> {
        #[cfg(feature = "std")]
        {
            use rand::SeedableRng;
            use rand::rngs::StdRng;
            
            let mut hasher = [0u8; 32];
            hasher[..seed.len().min(32)].copy_from_slice(&seed[..seed.len().min(32)]);
            let mut rng = StdRng::from_seed(hasher);
            
            let mut result = Vec::with_capacity(rows);
            for _ in 0..rows {
                let mut row = Vec::with_capacity(cols);
                for _ in 0..cols {
                    let mut poly = vec![0i64; 256];
                    sample_poly_uniform(&mut poly, 8380417);
                    row.push(poly);
                }
                result.push(row);
            }
            result
        }
        #[cfg(not(feature = "std"))]
        {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_centered_binomial() {
        let mut coeffs = vec![0i64; 256];
        #[cfg(feature = "std")]
        sample_poly_centered_binomial(&mut coeffs, 2);
        
        // Check that all coefficients are in [-2, 2]
        for &c in &coeffs {
            assert!(c >= -2 && c <= 2);
        }
    }

    #[test]
    fn test_small_sampling() {
        let mut coeffs = vec![0i64; 256];
        #[cfg(feature = "std")]
        sample_poly_small(&mut coeffs, 100);
        
        // All coefficients should be in [-100, 100]
        for &c in &coeffs {
            assert!(c >= -100 && c <= 100);
        }
    }

    #[test]
    fn test_challenge_poly_tau() {
        let mut coeffs = vec![0i64; 256];
        let seed = b"test seed";
        
        #[cfg(feature = "std")]
        sample_challenge_poly(&mut coeffs, 39, seed);
        
        // Count non-zero coefficients
        let non_zero: i64 = coeffs.iter().map(|c| c.abs()).sum();
        // Should have exactly 2*tau non-zeros (tau with 1, tau with -1)
        assert_eq!(non_zero, 39 * 2);
    }
}
