//! Discrete Gaussian distribution for lattice cryptography.
//!
//! The discrete Gaussian distribution is crucial for LWE and Ring-LWE schemes.
//! It samples integers with probability proportional to exp(-π·x²/σ²),
//! where σ is the standard deviation.
//!
//! # Security Considerations
//!
//! The width of the Gaussian (σ) directly affects security:
//! - Too small: scheme becomes vulnerable to attacks
//! - Too large: increases ciphertext size and decryption failures
//!
//! Typical values:
//! - Kyber: σ ≈ 1.0 to 1.5
//! - Dilithium: varies by parameter set
//!
//! # Example
//!
//! ```
//! use lambdaworks_math::lattice_crypto::DiscreteGaussian;
//!
//! // Create a sampler with σ = 3.0
//! let gaussian = DiscreteGaussian::new(3.0);
//!
//! // Sample a value
//! #[cfg(feature = "std")]
//! {
//!     let sample = gaussian.sample();
//!     // Sample is an integer, typically small
//!     assert!(sample.abs() < 20); // Very likely true
//! }
//! ```

use alloc::vec::Vec;

/// Discrete Gaussian sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscreteGaussian {
    /// Standard deviation σ
    sigma: f64,
    /// Precomputed normalization constant
    normalization: f64,
}

impl DiscreteGaussian {
    /// Creates a new discrete Gaussian sampler.
    ///
    /// # Arguments
    ///
    /// * `sigma` - Standard deviation (must be positive)
    ///
    /// # Panics
    ///
    /// Panics if sigma is not positive.
    ///
    /// # Example
    ///
    /// ```
    /// use lambdaworks_math::lattice_crypto::DiscreteGaussian;
    ///
    /// let gaussian = DiscreteGaussian::new(3.0);
    /// ```
    pub fn new(sigma: f64) -> Self {
        assert!(sigma > 0.0, "Sigma must be positive");
        
        // Normalization for discrete Gaussian
        // Σ exp(-π·x²/σ²) for x ∈ ℤ
        let normalization = Self::compute_normalization(sigma);
        
        Self {
            sigma,
            normalization,
        }
    }

    /// Returns the standard deviation.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Computes the normalization constant Σ exp(-π·x²/σ²).
    /// Uses an approximation by summing over a sufficient range.
    fn compute_normalization(sigma: f64) -> f64 {
        // Sum over range [-k·σ, k·σ] where k is large enough
        let k = 10.0;
        let range = (k * sigma).ceil() as i64;
        
        let mut sum = 0.0;
        for x in -range..=range {
            sum += Self::gaussian_pdf(x as f64, sigma);
        }
        sum
    }

    /// Gaussian probability density function.
    fn gaussian_pdf(x: f64, sigma: f64) -> f64 {
        (-std::f64::consts::PI * x * x / (sigma * sigma)).exp()
    }

    /// Probability mass for integer x.
    fn probability(&self, x: i64) -> f64 {
        Self::gaussian_pdf(x as f64, self.sigma) / self.normalization
    }

    /// Samples from the discrete Gaussian distribution.
    ///
    /// Uses rejection sampling with a bounding box.
    ///
    /// # Returns
    ///
    /// An integer sampled from the discrete Gaussian.
    #[cfg(feature = "std")]
    pub fn sample(&self) -> i64 {
        use rand::Rng;
        use rand::thread_rng;
        
        let mut rng = thread_rng();
        
        // Rejection sampling
        // Sample uniformly from a bounding box and accept with probability
        // proportional to the Gaussian
        loop {
            // Sample from range [-10σ, 10σ]
            let range = (10.0 * self.sigma).ceil() as i64;
            let x = rng.gen_range(-range..=range);
            
            // Acceptance probability
            let prob = Self::gaussian_pdf(x as f64, self.sigma);
            let accept = rng.gen::<f64>() < prob;
            
            if accept {
                return x;
            }
        }
    }

    /// Samples a vector of discrete Gaussians.
    ///
    /// # Arguments
    ///
    /// * `n` - Number of samples to generate
    ///
    /// # Returns
    ///
    /// A vector of n samples.
    #[cfg(feature = "std")]
    pub fn sample_vector(&self, n: usize) -> Vec<i64> {
        (0..n).map(|_| self.sample()).collect()
    }

    /// Computes the probability mass function for a range of values.
    ///
    /// # Arguments
    ///
    /// * `range` - Range of integers to compute PMF for
    ///
    /// # Returns
    ///
    /// Vector of (value, probability) pairs.
    pub fn pmf_range(&self, range: std::ops::RangeInclusive<i64>) -> Vec<(i64, f64)> {
        range.map(|x| (x, self.probability(x))).collect()
    }

    /// Returns the tail bound: probability that |x| > t·σ is < exp(-π·t²).
    pub fn tail_bound(&self, t: f64) -> f64 {
        (-std::f64::consts::PI * t * t).exp()
    }
}

/// Parameters for the discrete Gaussian commonly used in lattice schemes.
pub mod params {
    use super::DiscreteGaussian;

    /// Kyber-512 parameters: σ ≈ 1.0
    pub fn kyber_512() -> DiscreteGaussian {
        DiscreteGaussian::new(1.0)
    }

    /// Kyber-768/1024 parameters: σ ≈ 1.0
    pub fn kyber_768() -> DiscreteGaussian {
        DiscreteGaussian::new(1.0)
    }

    /// Learning With Errors with standard deviation 3.0 (common for basic LWE)
    pub fn lwe_standard() -> DiscreteGaussian {
        DiscreteGaussian::new(3.0)
    }

    /// High security parameters with larger Gaussian
    pub fn high_security() -> DiscreteGaussian {
        DiscreteGaussian::new(6.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gaussian_creation() {
        let gaussian = DiscreteGaussian::new(3.0);
        assert_eq!(gaussian.sigma(), 3.0);
    }

    #[test]
    #[should_panic(expected = "Sigma must be positive")]
    fn test_gaussian_zero_sigma() {
        DiscreteGaussian::new(0.0);
    }

    #[test]
    fn test_probability_sum() {
        let gaussian = DiscreteGaussian::new(3.0);
        let pmf = gaussian.pmf_range(-20..=20);
        
        let sum: f64 = pmf.iter().map(|(_, p)| p).sum();
        // Should be close to 1.0 (within numerical error)
        assert!((sum - 1.0).abs() < 0.01, "PMF sum = {}", sum);
    }

    #[test]
    fn test_tail_bound() {
        let gaussian = DiscreteGaussian::new(3.0);
        
        // For t=2, probability of |x| > 2σ should be < exp(-4π) ≈ 3.5e-6
        let bound = gaussian.tail_bound(2.0);
        assert!(bound < 1e-5);
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_sample_statistics() {
        let gaussian = DiscreteGaussian::new(3.0);
        let samples: Vec<i64> = (0..1000).map(|_| gaussian.sample()).collect();
        
        // Check that samples are mostly within a reasonable range
        let max_abs = samples.iter().map(|x| x.abs()).max().unwrap();
        assert!(max_abs < 30, "Max absolute value {} too large", max_abs);
        
        // Check that mean is close to 0
        let mean: f64 = samples.iter().sum::<i64>() as f64 / samples.len() as f64;
        assert!(mean.abs() < 0.5, "Mean {} too far from 0", mean);
    }
}
