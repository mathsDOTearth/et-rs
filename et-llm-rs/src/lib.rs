//! Transformer (LLM) operators for the Esperanto ET-SoC-1.
//!
//! This crate is a layer above the ET-SoC-1 SDK: it uses the host driver
//! `et_soc1` (crate `et-rs`) and the shared ABI `et_abi`, and its device
//! kernels live in the companion crate `et-llm-k-rs`, written with
//! `et_kernel` (crate `et-k-rs`). The SDK crates do not depend on it.
//!
//! # Modules
//!
//! - [`abi`]: the launch-argument structs and layout constants shared with the
//!   kernels. `no_std`; always present.
//! - `attention` (feature `host`, enabled by default): the validating host
//!   launcher for the fused scaled-dot-product attention kernel
//!   `attention-rs`.
//!
//! # Use from a kernel crate
//!
//! A device crate depends on this crate with `default-features = false`,
//! which leaves only [`abi`] and removes the dependency on `et-rs`:
//!
//! ```toml
//! et-llm-rs = { version = "0.2", default-features = false }
//! ```

#![cfg_attr(not(feature = "host"), no_std)]

pub mod abi;

#[cfg(feature = "host")]
pub mod attention;
