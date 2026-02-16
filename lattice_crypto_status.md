# Lattice Cryptography Status

## Overview
Post-quantum cryptographic primitives based on lattice problems (LWE, Ring-LWE, NTRU).

## Implemented Modules

### 1. Dilithium (NIST Standard)
- **Location**: `crates/math/src/lattice_crypto/dilithium/` (math crate)
- **Files**:
  - `dilithium.rs` - Main Dilithium implementation (Sign, Verify, KeyGen)
  - `params.rs` - Dilithium2/3/5 parameter sets
  - `sampling.rs` - Polynomial sampling (centered binomial, uniform, small)
  - `shake256.rs` - SHAKE256-like functions for matrix expansion and challenge generation

### 2. LWE (Learning With Errors)
- **Location**: `crates/crypto/src/lattice_crypto/lwe.rs` (crypto crate)
- Basic LWE encryption scheme
- Key generation, encryption, decryption

### 3. Ring-LWE
- **Location**: `crates/crypto/src/lattice_crypto/ring_lwe.rs` (crypto crate)
- Ring-LWE cryptographic scheme

### 4. Discrete Gaussian Sampling
- **Location**: `crates/math/src/lattice_crypto/discrete_gaussian.rs` (math crate)
- Implementation for lattice cryptography

### 5. Polynomial Rings
- **Location**: `crates/math/src/lattice_crypto/polynomial_ring.rs` (math crate)
- Operations in ℤ_q[x]/(x^n + 1)

### 6. BigInt Utilities
- **Location**: `crates/math/src/lattice_crypto/bigint.rs` (math crate)
- Big integer operations for lattice cryptography

## Usage Example (Dilithium)

```rust
use lambdaworks_math::lattice_crypto::dilithium::{dilithium2, DilithiumPublicKey, DilithiumSecretKey};

// Create a Dilithium2 signer
let signer = dilithium2();

// Generate key pair
let (pk, sk) = signer.generate_keypair();

// Sign a message
let message = b"Hello, World!";
let signature = signer.sign(&sk, message);

// Verify the signature
let is_valid = signer.verify(&pk, message, &signature);
assert!(is_valid);
```

## Current Status

### ✅ Complete
- Dilithium basic implementation
- LWE scheme
- Ring-LWE scheme
- Discrete Gaussian sampling
- Polynomial ring operations
- SHAKE256-like functions (placeholder)

### 🚧 Needs Improvement for Production
1. **SHAKE256 Integration**: Replace placeholder with proper sha3 crate + XOF
2. **NTT Implementation**: Add Number Theoretic Transform for fast polynomial multiplication
3. **Replace BigInt with i64**: For q < 2^23 (like Dilithium's q=8380417)
4. **Constant-time Operations**: Add subtle crate for timing-safe operations
5. **KAT Tests**: Add Known Answer Tests with official NIST vectors
6. **Hint Mechanism**: Complete Dilithium's hint handling

## Files Structure

### math crate (`crates/math/src/lattice_crypto/`)
```
lattice_crypto/
├── bigint.rs
├── dilithium/
│   ├── dilithium.rs
│   ├── mod.rs
│   ├── params.rs
│   ├── sampling.rs
│   └── shake256.rs
├── discrete_gaussian.rs
└── polynomial_ring.rs
```

### crypto crate (`crates/crypto/src/lattice_crypto/`)
```
lattice_crypto/
├── lwe.rs
└── ring_lwe.rs
```

## Branch
- **Branch name**: `feat/lattice-crypto`
- **Commit**: `4a63ae7`
- **Based on**: `origin/main`

## References
- Dilithium spec: https://falcon-sign.info/
- NIST PQC Standardization: https://csrc.nist.gov/projects/post-quantum-cryptography
- Lattice-based cryptography concepts: LWE, Ring-LWE problems
