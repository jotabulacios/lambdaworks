# Post-Quantum Cryptography Implementations in LambdaWorks

## Overview

This document summarizes the post-quantum cryptographic implementations available in the LambdaWorks repository. Post-quantum cryptography refers to cryptographic algorithms that are believed to be secure against attacks by both classical and quantum computers.

## Implemented Schemes

### 1. Lattice-Based Cryptography

#### Dilithium (NIST Standard)
- **Status**: Implemented
- **Location**: `crates/math/src/lattice_crypto/dilithium/`
- **Description**: Digital signature scheme based on Module-LWE problem, NIST post-quantum standard
- **Features**:
  - Dilithium2/3/5 parameter sets
  - Key generation, signing, verification
  - Polynomial sampling (centered binomial, uniform, small)
- **Reference**: https://falcon-sign.info/

#### LWE (Learning With Errors)
- **Status**: Implemented
- **Location**: `crates/crypto/src/lattice_crypto/lwe.rs` (crypto crate)
- **Description**: Foundation of many post-quantum cryptographic schemes
- **Features**:
  - Key generation
  - Encryption
  - Decryption

#### Ring-LWE
- **Status**: Implemented
- **Location**: `crates/crypto/src/lattice_crypto/ring_lwe.rs` (crypto crate)
- **Description**: Ring-based variant of LWE for more efficient computations

### 2. Hash-Based Signatures

#### XMSS (eXtended Merkle Signature Scheme)
- **Status**: Implemented
- **Location**: `examples/xmss-signature/` (en el repositorio original)
- **Description**: Hash-based signature scheme providing post-quantum security
- **Features**:
  - Based on RFC 8391
  - WOTS+ one-time signatures
  - L-Tree compression
  - Merkle tree authentication
- **Parameters**:
  - n = 32 (hash output size)
  - w = 16 (Winternitz parameter)
  - h = 10 (tree height, 1024 signatures)
- **Reference**: Inspired by Ethereum's [LeanSig proposal](https://eprint.iacr.org/2025/055)

### 3. Other Post-Quantum Elements

#### STARKs (Scalable Transparent Arguments of Knowledge)
- **Status**: Implemented
- **Location**: `crates/provers/stark/`
- **Description**: Transparent (no trusted setup) and post-quantum secure argument of knowledge
- **Security**: Depends on collision-resistant hash functions
- **Reference**: https://eprint.iacr.org/2018/046

## Additional Information

### FROST Threshold Signatures
- **Location**: `examples/frost-signature/`
- **Description**: Threshold signature scheme (not specifically post-quantum but can be combined with post-quantum schemes)

## References

- NIST PQC Standardization: https://csrc.nist.gov/projects/post-quantum-cryptography
- RFC 8391: XMSS
- Hash-Based Multi-Signatures for Post-Quantum Ethereum: https://eprint.iacr.org/2025/055

## Related Documentation

See `lattice_crypto_status.md` for detailed status of lattice cryptography implementations.
