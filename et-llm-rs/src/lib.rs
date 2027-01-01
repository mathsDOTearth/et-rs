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
//! - `decode` (feature `host`): the packing of weights, the rotary table and
//!   the validating launcher of the operators of the kernel image `decode-rs`,
//!   for one token and for a batch of up to 128 (products with f16, Q8_0, Q4_K
//!   and Q6_K matrices, normalisation, rotary embedding with key/value cache
//!   append, SwiGLU, attention over the cache, and the operators of hybrid,
//!   mixture-of-experts and multi-stream models), with a per-operator profile
//!   of device cycles.
//! - `decoder` (feature `host`): decoding steps of the Llama, Qwen3.5, Qwen3.6
//!   and Qwen 4 families over one token or a batch, with speculative decoding,
//!   as a sequence of the `decode` operators over weights that the caller has
//!   placed on the device.
//!
//! # Use from a kernel crate
//!
//! A device crate depends on this crate with `default-features = false`,
//! which leaves only [`abi`] and removes the dependency on `et-rs`:
//!
//! ```toml
//! et-llm-rs = { version = "0.13", default-features = false }
//! ```

#![cfg_attr(not(feature = "host"), no_std)]

pub mod abi;

#[cfg(feature = "host")]
pub mod attention;

#[cfg(feature = "host")]
pub mod decode;

#[cfg(feature = "host")]
pub mod decoder;
