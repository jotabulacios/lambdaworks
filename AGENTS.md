# AGENTS.md

## Cursor Cloud specific instructions

This is **lambdaworks**, a pure Rust cryptographic library (Cargo workspace) for zero-knowledge proofs. No external services, databases, or containers are needed.

### Toolchain

- Requires Rust **stable ≥ 1.85** (the Plonky3 dependency uses `edition2024`). The environment ships with an older default; the update script handles `rustup update stable && rustup default stable`.

### Key commands

| Task | Command |
|------|---------|
| Build | `cargo build --workspace` |
| Test | `cargo test --workspace` (or `make test`) |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` |
| Full lint (all feature flags) | `make clippy` |
| Coverage | `make coverage` (needs `cargo-llvm-cov` + `cargo-nextest`) |

### Gotchas

- The full `make clippy` target runs clippy three times with different feature flags (`wasm`, `parallel`, default). If you only need a quick lint pass, use `cargo clippy --workspace --all-targets -- -D warnings`.
- The full test suite (`cargo test --workspace`) takes ~3 minutes; individual crate tests are faster (e.g., `cargo test -p lambdaworks-math`).
- GPU features (`cuda`, `metal`) require hardware and SDKs not present in this environment; do not enable those feature flags.
- Example binaries live in `examples/` and are run via `cargo run -p <example-name>`. See each example's `README.md` for usage.
