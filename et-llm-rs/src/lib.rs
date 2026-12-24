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
//! - `decode` (feature `host`): f16 weight packing, the rotary table and the
//!   validating launcher of the single-token decoding operators of the
//!   kernel image `decode-rs` (matrix-vector product, RMS normalisation,
//!   rotary embedding with key/value cache append, SwiGLU and attention
//!   over the cache), with a per-operator profile of device cycles.
//! - `decoder` (feature `host`): one decoding step of a Llama-family
//!   transformer, the per-layer launch sequence of the `decode` operators
//!   over weights that the caller has placed on the device.
//!
//! # Use from a kernel crate
//!
//! A device crate depends on this crate with `default-features = false`,
//! which leaves only [`abi`] and removes the dependency on `et-rs`:
//!
//! ```toml
//! et-llm-rs = { version = "0.10", default-features = false }
//! ```

#![cfg_attr(not(feature = "host"), no_std)]

pub mod abi;

#[cfg(feature = "host")]
pub mod attention;

#[cfg(feature = "host")]
pub mod decode;

#[cfg(feature = "host")]
pub mod decoder;
