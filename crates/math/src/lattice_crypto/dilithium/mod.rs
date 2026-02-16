//! Dilithium digital signature scheme.
//!
//! This module provides an implementation of the Dilithium signature scheme,
//! a NIST post-quantum standard based on Module-LWE.
//!
//! # Usage
//!
//! ```
//! use lambdaworks_math::lattice_crypto::dilithium::{dilithium2, DilithiumPublicKey, DilithiumSecretKey};
//!
//! // Create a Dilithium2 signer
//! let signer = dilithium2();
//!
//! // Generate key pair
//! let (pk, sk) = signer.generate_keypair();
//!
//! // Sign a message
//! let message = b"Hello, World!";
//! let signature = signer.sign(&sk, message);
//!
//! // Verify the signature
//! let is_valid = signer.verify(&pk, message, &signature);
//! assert!(is_valid);
//! ```

pub mod dilithium;
pub mod params;
pub mod sampling;
pub mod shake256;

pub use dilithium::{DilithiumPublicKey, DilithiumSecretKey, DilithiumSignature, DilithiumSigner, dilithium2, dilithium3, dilithium5};
pub use params::DilithiumParams;
pub use sampling::{sample_challenge_poly, sample_poly_centered_binomial, sample_poly_small, sample_poly_uniform};
pub use shake256::{expand_matrix, generate_challenge, shake256_hash, Shake256Reader};
