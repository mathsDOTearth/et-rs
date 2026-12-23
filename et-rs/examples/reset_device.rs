//! Recovers a device whose DMA transfers no longer complete, by a full ETSOC
//! reset ([`Device::reset_device`]), and verifies a transfer afterwards.
//!
//! No transfer precedes the reset, in contrast to `reset_test`, which cannot
//! reach its full reset when transfers do not complete. The driver refuses the
//! reset while another process holds the operations node open. The reset
//! discards the contents of device DRAM.
//!
//! Usage:
//! ```text
//! cargo run --release -p et-rs --example reset_device
//! ```

use std::time::Duration;

use et_soc1::{Device, DmaOptions, Error};

/// Bytes written to device DRAM and read back.
const TRANSFER_BYTES: usize = 1 << 20;

/// Limit of each transfer, which by default has none.
const TRANSFER_LIMIT: Duration = Duration::from_secs(10);

fn main() -> et_soc1::Result<()> {
    println!("full device reset ...");
    let device = Device::open(0)?.reset_device()?;
    println!("  device re-opened: OK");

    println!("transfer of {TRANSFER_BYTES} bytes to the device and back ...");
    let options = DmaOptions::new().with_timeout(TRANSFER_LIMIT);
    let written: Vec<u8> = (0..TRANSFER_BYTES)
        .map(|index| (index % 251) as u8)
        .collect();
    let mut read = vec![0_u8; TRANSFER_BYTES];
    let region = device.alloc(TRANSFER_BYTES as u64)?;
    device.memcpy_h2d_opts(&written, region.addr, &options)?;
    device.memcpy_d2h_opts(region.addr, &mut read, &options)?;
    if read != written {
        return Err(Error::Protocol(
            "the bytes read back differ from those written".into(),
        ));
    }
    println!("  transfer: OK");
    println!("\nreset_device PASSED");
    Ok(())
}
