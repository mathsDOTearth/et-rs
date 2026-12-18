// Links the kernels with the et-k-rs linker script and checks that the build
// enables the F extension.
//
// `cargo:rustc-link-arg` in a dependency's build script does not reach this
// package's binaries, so et-k-rs (`links = "et_kernel"`) publishes the path of
// its staged linker script as `DEP_ET_KERNEL_LINK_LD`, and whether its `simd`
// module is compiled as `DEP_ET_KERNEL_FP_REGISTERS`. Both are set only for a
// riscv64 target; on any other target (IDE checks) nothing is emitted.
use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_ET_KERNEL_LINK_LD");
    println!("cargo:rerun-if-env-changed=DEP_ET_KERNEL_FP_REGISTERS");

    if env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default() != "riscv64" {
        return;
    }

    if env::var("DEP_ET_KERNEL_FP_REGISTERS").as_deref() != Ok("1") {
        panic!(
            "et-llm-k-rs needs et_kernel::simd, which requires the F extension: build with \
             `-C target-feature=+f` (as .cargo/config.toml does)"
        );
    }

    let link_ld = env::var("DEP_ET_KERNEL_LINK_LD").expect(
        "et-k-rs did not publish DEP_ET_KERNEL_LINK_LD (et-k-rs 0.7.0 or later is required)",
    );
    println!("cargo:rustc-link-arg-bins=-T{link_ld}");
}
