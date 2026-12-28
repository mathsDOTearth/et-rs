//! Stage durations of an attention, as left in its workspace by the
//! `decode-rs` image built with the feature `attention-timing`; shared by the
//! `attention_timing` and `decode` examples.

use et_llm::abi::{
    DECODE_BLOCK, decode_attention_chunks, decode_attention_scores_offset, decode_attention_worker,
};
use et_llm::decode::{HeadShape, decode_attention_chunk_blocks};
use et_soc1::transport::Transport;
use et_soc1::{Device, DeviceRegion, Result};

/// Launches longer than this, in cycles, count as stalled; undisturbed
/// attentions over 4000 positions (32:8 heads of dimension 128) take 0.3 to
/// 1.1 million.
pub const STALL_CYCLES: u64 = 2_000_000;
/// Words of one timing line.
const LINE_WORDS: usize = 8;

/// The largest and the median of one duration over the workers, and the item
/// `(head, chunk)` of the largest.
struct Extreme {
    largest: u64,
    median: u64,
    item: (u32, u32),
}

impl Extreme {
    /// `values` must not be empty.
    fn of(values: impl Iterator<Item = (u64, (u32, u32))>) -> Self {
        let mut sorted: Vec<_> = values.collect();
        sorted.sort_unstable();
        let (largest, item) = sorted[sorted.len() - 1];
        Self {
            largest,
            median: sorted[sorted.len() / 2].0,
            item,
        }
    }

    fn print(&self, stage: &str, shape: &HeadShape, chunks: u32, n_shires: u32) {
        let (head, chunk) = self.item;
        let (shire, minion) = decode_attention_worker(
            head,
            chunk,
            chunks,
            shape.query_heads,
            shape.kv_heads,
            n_shires,
        );
        println!(
            "      {stage:<26} median {:>10}, longest {:>10} (head {head}, chunk {chunk}, \
             shire {shire}, Minion {minion})",
            self.median, self.largest
        );
    }
}

/// The epoch that the latest attention of several chunks left in the first
/// timing line of `workspace`, or `None` if the image does not record
/// timings.
pub fn recorded_epoch(
    dev: &Device<impl Transport>,
    workspace: DeviceRegion,
) -> Result<Option<u64>> {
    let epoch = dev.download_slice::<u64>(workspace.addr, 1)?[0];
    Ok((1..=u64::from(u32::MAX)).contains(&epoch).then_some(epoch))
}

/// The polling mode of a launch of epoch `epoch`.
pub fn polling_mode(epoch: u64) -> &'static str {
    if epoch.is_multiple_of(2) {
        "continuous polling"
    } else {
        "paused polling"
    }
}

/// Prints the stage durations that the launch `epoch`, divided by the
/// launcher's policy, left in the workspace; only chunks of two or more
/// blocks have room for them.
pub fn print_stages(
    dev: &Device<impl Transport>,
    workspace: DeviceRegion,
    shape: &HeadShape,
    positions: u32,
    epoch: u64,
    n_shires: u32,
) -> Result<()> {
    let chunk_blocks =
        decode_attention_chunk_blocks(shape.query_heads, shape.kv_heads, positions, n_shires);
    if chunk_blocks < 2 {
        println!("      chunks of {chunk_blocks} blocks; stages omitted");
        return Ok(());
    }
    let words = dev.download_slice::<u64>(workspace.addr, (workspace.size / 8) as usize)?;
    let chunks = decode_attention_chunks(positions, chunk_blocks);
    let combining = chunks.min(shape.head_dim / DECODE_BLOCK);
    let line = |head: u32, chunk: u32, index: usize| {
        let scores =
            decode_attention_scores_offset(head, shape.head_dim, shape.context) as usize / 8;
        let first = scores + (chunk * chunk_blocks) as usize * LINE_WORDS + index * LINE_WORDS;
        &words[first..first + LINE_WORDS]
    };
    let items = || (0..shape.query_heads).flat_map(move |head| (0..chunks).map(move |c| (head, c)));
    let combinations =
        || (0..shape.query_heads).flat_map(move |head| (0..combining).map(move |c| (head, c)));

    let missing = items().filter(|&(h, c)| line(h, c, 0)[0] != epoch).count()
        + combinations()
            .filter(|&(h, c)| line(h, c, 1)[0] != epoch)
            .count();
    if missing > 0 {
        println!("      {missing} timing lines are not of this launch; stages omitted");
        return Ok(());
    }
    for (stage, word) in [
        ("computation", 1),
        ("write-back of record", 2),
        ("write-back of flag", 3),
    ] {
        Extreme::of(items().map(|(h, c)| (line(h, c, 0)[word], (h, c))))
            .print(stage, shape, chunks, n_shires);
    }
    for (stage, word) in [
        ("waits of a combination", 1),
        ("longest wait for a flag", 2),
        ("longest single poll", 5),
        ("polls (count)", 4),
        ("combination after waits", 6),
    ] {
        Extreme::of(combinations().map(|(h, c)| (line(h, c, 1)[word], (h, c))))
            .print(stage, shape, chunks, n_shires);
    }
    // The shires of the items that took longer than half a stall.
    let mut late = vec![0_u32; n_shires as usize];
    for (head, chunk) in items() {
        let item = line(head, chunk, 0);
        if item[1] + item[2] + item[3] > STALL_CYCLES / 2 {
            let (shire, _) = decode_attention_worker(
                head,
                chunk,
                chunks,
                shape.query_heads,
                shape.kv_heads,
                n_shires,
            );
            late[shire as usize] += 1;
        }
    }
    if late.iter().any(|&count| count > 0) {
        print!("      items above {} cycles:", STALL_CYCLES / 2);
        for (shire, count) in late.iter().enumerate().filter(|&(_, &count)| count > 0) {
            print!(" {count} of shire {shire};");
        }
        println!();
    }
    // The flag waited for longest, with the stages of the item that raised
    // it.
    if let Some((head, chunk)) = combinations().max_by_key(|&(h, c)| line(h, c, 1)[2]) {
        let awaited = line(head, chunk, 1)[3] as u32;
        let item = line(head, awaited, 0);
        println!(
            "      the longest wait was for chunk {awaited} of head {head}: computation {}, \
             record {}, flag {}",
            item[1], item[2], item[3]
        );
    }
    Ok(())
}
