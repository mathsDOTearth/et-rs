//! Exchange of vectors between two cards while a program runs on each; see
//! [`ExchangeLink`].

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use et_soc1::{DmaOptions, PinnedBuffer};

use super::*;
use crate::abi::{EXCHANGE_ABSENT, EXCHANGE_SLOTS, ExchangeSumArgs};

/// Submission queue of the transfers. The launches use queue 0, which a DMA
/// write, as it carries `BARRIER`, would drain first, and so wait for the end
/// of the program that awaits the data.
const TRANSFER_QUEUE: u16 = 1;
/// Initial limit of [`ExchangeLink::set_timeout`].
const DEFAULT_EXCHANGE_TIMEOUT: Duration = Duration::from_secs(5);

/// Arguments of [`DECODE_OPERATOR_EXCHANGE_SUM`] over `length` elements.
/// `spent` is the address and length of the vector sent two exchanges earlier.
///
/// # Errors
/// [`Error::Limit`] when `n_shires` is outside `1..=63`, a length is not a
/// nonzero multiple of [`DECODE_BLOCK`], a buffer is zero, unaligned or
/// overflows, or two of the buffers overlap.
pub fn exchange_sum_args(
    n_shires: u32,
    partial: u64,
    incoming: u64,
    output: u64,
    length: u32,
    spent: Option<(u64, u32)>,
) -> Result<ExchangeSumArgs> {
    check_shires(n_shires)?;
    check_exchange_length(length)?;
    let bytes = u64::from(length) * 4;
    let mut buffers = vec![
        Extent::new("partial", partial, bytes).check()?,
        Extent::new("incoming", incoming, bytes).check()?,
        Extent::new("output", output, bytes).check()?,
    ];
    if let Some((address, spent_length)) = spent {
        check_exchange_length(spent_length)?;
        buffers.push(Extent::new("spent", address, u64::from(spent_length) * 4).check()?);
    }
    for (index, buffer) in buffers.iter().enumerate() {
        for other in &buffers[..index] {
            buffer.check_disjoint(*other)?;
        }
    }
    let (spent, spent_length) = spent.unwrap_or((0, 0));
    Ok(ExchangeSumArgs {
        operator: DECODE_OPERATOR_EXCHANGE_SUM,
        n_shires,
        partial,
        incoming,
        output,
        spent,
        length,
        spent_length,
    })
}

fn check_exchange_length(length: u32) -> Result<()> {
    if length == 0 || !length.is_multiple_of(DECODE_BLOCK) {
        return Err(limit(format!(
            "an exchange of {length} elements, which must be a nonzero multiple of {DECODE_BLOCK}"
        )));
    }
    Ok(())
}

/// A vector on its way from one card to the other.
struct Message {
    /// Index of the exchange.
    sequence: u64,
    /// The elements as they lie in device memory.
    bytes: Vec<u8>,
}

/// One end of the connection between the host threads of two cards.
pub struct ExchangePeer {
    sender: Sender<Message>,
    receiver: Receiver<Message>,
}

impl ExchangePeer {
    /// The two ends of a connection.
    pub fn pair() -> (Self, Self) {
        let (first_sender, second_receiver) = channel();
        let (second_sender, first_receiver) = channel();
        (
            Self {
                sender: first_sender,
                receiver: first_receiver,
            },
            Self {
                sender: second_sender,
                receiver: second_receiver,
            },
        )
    }

    /// Sends `values` as the vector of exchange `sequence`, in place of a
    /// card. The sequence counts the exchanges of a link from zero.
    ///
    /// # Errors
    /// [`Error::Protocol`] when the other end no longer exists.
    pub fn send(&self, sequence: u64, values: &[f32]) -> Result<()> {
        let bytes = values.iter().flat_map(|value| value.to_le_bytes());
        self.send_message(Message {
            sequence,
            bytes: bytes.collect(),
        })
    }

    /// Waits for the vector of exchange `sequence`, in place of a card.
    ///
    /// # Errors
    /// [`Error::Protocol`] when the other end no longer exists, no vector
    /// arrives within `timeout`, or the vector is that of another exchange.
    pub fn receive(&self, sequence: u64, timeout: Duration) -> Result<Vec<f32>> {
        let message = self.receiver.recv_timeout(timeout).map_err(|e| match e {
            RecvTimeoutError::Disconnected => peer_is_absent(),
            RecvTimeoutError::Timeout => Error::Protocol(format!(
                "no vector arrived for exchange {sequence} within {timeout:?}"
            )),
        })?;
        check_sequence(&message, sequence)?;
        let words = message.bytes.as_chunks::<4>().0;
        Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
    }

    fn send_message(&self, message: Message) -> Result<()> {
        self.sender.send(message).map_err(|_| peer_is_absent())
    }

    /// The message of exchange `sequence`, if it has arrived.
    fn try_receive(&self, sequence: u64) -> Result<Option<Message>> {
        match self.receiver.try_recv() {
            Ok(message) => {
                check_sequence(&message, sequence)?;
                Ok(Some(message))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(peer_is_absent()),
        }
    }
}

fn peer_is_absent() -> Error {
    Error::Protocol("the thread of the other card has ended".to_owned())
}

fn check_sequence(message: &Message, sequence: u64) -> Result<()> {
    if message.sequence != sequence {
        return Err(Error::Protocol(format!(
            "the other card sent the vector of exchange {} in place of exchange {sequence}",
            message.sequence
        )));
    }
    Ok(())
}

/// An exchange reserved by [`ExchangeLink::exchange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub(crate) sequence: u64,
    pub(crate) partial: u64,
    pub(crate) incoming: u64,
    pub(crate) spent: Option<(u64, u32)>,
    pub(crate) length: u32,
}

impl Exchange {
    /// Device address at which the program writes the partial sum of this
    /// card, in full and once, before the phase of the exchange.
    pub fn partial(&self) -> u64 {
        self.partial
    }

    /// Elements of the vector.
    pub fn length(&self) -> u32 {
        self.length
    }

    /// Index among the exchanges of the link.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// Host buffers for the messages of one length.
struct TransferBuffers<'a> {
    length: u32,
    from_card: PinnedBuffer<'a>,
    to_card: PinnedBuffer<'a>,
}

/// The message buffers of one card and its connection to the thread of the
/// other, for the exchange of vectors while a program runs on each card.
///
/// A product divided between two cards by the columns of its matrix leaves a
/// partial sum on each. [`DecodeProgram::exchange_sum`] appends the operator
/// that adds the partial sum of the other card, and [`run`](Self::run) launches
/// the program and carries the partial sums between the cards through the host
/// as they are produced. The protocol is described at [`ExchangeSumArgs`].
///
/// Each card is driven by a host thread of its own, with its own [`Device`],
/// [`DecodeLauncher`] and link; the threads are connected by the two ends of
/// [`ExchangePeer::pair`]. Both threads reserve exchanges of the same lengths
/// in the same order:
///
/// ```text
/// let sum = link.exchange(rows)?;
/// program.matvec(half_of_weights, half_of_input, None, sum.partial(), rows, cols / 2)?;
/// program.exchange_sum(&sum, output)?;
/// link.run(&program)?;
/// ```
///
/// After an error the state of the message buffers is unknown, and the link
/// refuses further programs.
pub struct ExchangeLink<'a, Tr: Transport> {
    dev: &'a Device<Tr>,
    peer: ExchangePeer,
    /// The outgoing buffers, followed by the incoming ones.
    region: DeviceRegion,
    /// Elements of each buffer.
    capacity: u32,
    timeout: Duration,
    /// Exchanges reserved since the link was created.
    reserved: u64,
    /// Lengths of the last messages, by buffer.
    lengths: [u32; EXCHANGE_SLOTS as usize],
    /// The exchanges reserved and not yet performed.
    pending: Vec<Exchange>,
    buffers: Vec<TransferBuffers<'a>>,
    failed: bool,
}

impl<'a, Tr: Transport> ExchangeLink<'a, Tr> {
    /// A link for vectors of up to `capacity` elements from the card of
    /// `launcher` to that of the other end of `peer`. The link serves every
    /// launcher of that card.
    ///
    /// # Errors
    /// [`Error::Limit`] when `capacity` is not a nonzero multiple of
    /// [`DECODE_BLOCK`] or the device has a single submission queue;
    /// allocation, launch and transport errors.
    pub fn new(
        launcher: &DecodeLauncher<'a, Tr>,
        peer: ExchangePeer,
        capacity: u32,
    ) -> Result<Self> {
        check_exchange_length(capacity)?;
        check_barrier_shires(launcher.n_shires)?;
        let dev = launcher.dev;
        let queues = dev.transport().sq_count()?;
        if queues <= TRANSFER_QUEUE {
            return Err(limit(format!(
                "an exchange during a launch requires {} submission queues; the device has \
                 {queues}",
                TRANSFER_QUEUE + 1
            )));
        }
        let region = dev.alloc(2 * u64::from(EXCHANGE_SLOTS) * u64::from(capacity) * 4)?;
        // Lines left at these addresses by an earlier use must neither be read
        // in place of a message nor be written back over one.
        launcher.evict_workspace(region)?;
        dev.fill(region, EXCHANGE_ABSENT as u8)?;
        Ok(Self {
            dev,
            peer,
            region,
            capacity,
            timeout: DEFAULT_EXCHANGE_TIMEOUT,
            reserved: 0,
            lengths: [0; EXCHANGE_SLOTS as usize],
            pending: Vec::new(),
            buffers: Vec::new(),
            failed: false,
        })
    }

    /// Limits the time from one exchange of a program to the next, or from the
    /// launch to the first, 5 s by default. The kernel abandons a wait for the
    /// other card after about 1.5 s.
    pub fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }

    /// Reserves the next exchange, of `length` elements. The exchanges are
    /// performed once each, in the order of their reservation, by the programs
    /// to which they are appended.
    ///
    /// # Errors
    /// [`Error::Limit`] when `length` exceeds the capacity of the link or is
    /// not a nonzero multiple of [`DECODE_BLOCK`]; allocation errors of the
    /// host buffers.
    pub fn exchange(&mut self, length: u32) -> Result<Exchange> {
        let exchange = self.next_exchange(length)?;
        if !self.buffers.iter().any(|buffers| buffers.length == length) {
            let bytes = length as usize * 4;
            self.buffers.push(TransferBuffers {
                length,
                from_card: self.dev.alloc_pinned(bytes)?,
                to_card: self.dev.alloc_pinned(bytes)?,
            });
        }
        let slot = exchange.sequence % u64::from(EXCHANGE_SLOTS);
        self.lengths[slot as usize] = length;
        self.reserved += 1;
        self.pending.push(exchange);
        Ok(exchange)
    }

    /// The exchange that [`exchange`](Self::exchange) would reserve next, which
    /// serves the construction of a program that is not run.
    ///
    /// # Errors
    /// As [`exchange`](Self::exchange), without the allocation.
    pub(crate) fn next_exchange(&self, length: u32) -> Result<Exchange> {
        check_exchange_length(length)?;
        if length > self.capacity {
            return Err(limit(format!(
                "an exchange of {length} elements over a link for {}",
                self.capacity
            )));
        }
        let sequence = self.reserved;
        let slots = u64::from(EXCHANGE_SLOTS);
        let slot = sequence % slots;
        let spent = sequence.checked_sub(2).map(|earlier| {
            let slot = earlier % slots;
            (self.buffer(slot), self.lengths[slot as usize])
        });
        Ok(Exchange {
            sequence,
            partial: self.buffer(slot),
            incoming: self.buffer(slots + slot),
            spent,
            length,
        })
    }

    /// Device address of buffer `index`.
    fn buffer(&self, index: u64) -> u64 {
        self.region.addr + index * u64::from(self.capacity) * 4
    }

    /// Launches `program`, of a launcher of the card of this link, and performs
    /// its exchanges, which must be the earliest of those reserved and not yet
    /// performed. The thread of the other card must run a program with the same
    /// exchanges.
    ///
    /// # Errors
    /// [`Error::Limit`] when the exchanges of the program are not the next of
    /// those reserved, or the link has failed; [`Error::Protocol`] when the other
    /// thread ends or the limit of [`set_timeout`](Self::set_timeout) is
    /// exceeded; errors as [`DecodeProgram::run`].
    pub fn run(&mut self, program: &DecodeProgram<'_, 'a, Tr>) -> Result<LaunchResult> {
        if self.failed {
            return Err(limit("the link has failed earlier".to_owned()));
        }
        if !core::ptr::eq(self.dev, program.launcher.dev)
            || !self.pending.starts_with(&program.exchanges)
        {
            return Err(limit(
                "the exchanges of the program are not the next of those reserved from this link, \
                 each once and in order"
                    .to_owned(),
            ));
        }
        let result = program
            .launcher
            .run_program(program, || self.carry_all(&program.exchanges));
        self.failed = result.is_err();
        self.pending.drain(..program.exchanges.len());
        result
    }

    /// Carries the vectors of `exchanges`.
    fn carry_all(&mut self, exchanges: &[Exchange]) -> Result<()> {
        let options = DmaOptions::new()
            .on_sq(TRANSFER_QUEUE)
            .with_timeout(self.timeout);
        for exchange in exchanges {
            let buffers = self
                .buffers
                .iter_mut()
                .find(|buffers| buffers.length == exchange.length)
                .expect("the reservation allocated the buffers of its length");
            carry(
                self.dev,
                &self.peer,
                exchange,
                buffers,
                &options,
                self.timeout,
            )?;
        }
        Ok(())
    }
}

/// Carries the two vectors of one exchange, each as soon as it is available:
/// that of this card to the other thread, and that of the other card to this
/// card.
fn carry<Tr: Transport>(
    dev: &Device<Tr>,
    peer: &ExchangePeer,
    exchange: &Exchange,
    buffers: &mut TransferBuffers<'_>,
    options: &DmaOptions,
    timeout: Duration,
) -> Result<()> {
    let sequence = exchange.sequence;
    let (mut sent, mut delivered) = (false, false);
    let start = Instant::now();
    while !(sent && delivered) {
        if !sent {
            dev.memcpy_d2h_pinned_opts(exchange.partial, &mut buffers.from_card, options)?;
            if is_complete(buffers.from_card.as_slice()) {
                peer.send_message(Message {
                    sequence,
                    bytes: buffers.from_card.as_slice().to_vec(),
                })?;
                sent = true;
            }
        }
        if !delivered {
            if let Some(message) = peer.try_receive(sequence)? {
                if message.bytes.len() != buffers.to_card.len() {
                    return Err(Error::Protocol(format!(
                        "exchange {sequence}: the other card sent {} bytes in place of {}",
                        message.bytes.len(),
                        buffers.to_card.len()
                    )));
                }
                buffers
                    .to_card
                    .as_mut_slice()
                    .copy_from_slice(&message.bytes);
                dev.memcpy_h2d_pinned_opts(&mut buffers.to_card, exchange.incoming, options)?;
                delivered = true;
            } else if sent {
                std::hint::spin_loop();
            }
        }
        if !(sent && delivered) && start.elapsed() > timeout {
            return Err(Error::Protocol(format!(
                "exchange {sequence} exceeded {timeout:?}: vector of this card {}, vector of the \
                 other card {}",
                if sent { "sent" } else { "incomplete" },
                if delivered { "delivered" } else { "missing" },
            )));
        }
    }
    Ok(())
}

/// Whether no word of `bytes` is absent.
fn is_complete(bytes: &[u8]) -> bool {
    let words = bytes.as_chunks::<4>().0;
    // Without an early exit, so that the comparison is vectorised.
    words
        .iter()
        .filter(|word| u32::from_le_bytes(**word) == EXCHANGE_ABSENT)
        .count()
        == 0
}

impl<'a, Tr: Transport> DecodeProgram<'_, 'a, Tr> {
    /// Appends [`DECODE_OPERATOR_EXCHANGE_SUM`]: `output` receives the sum of
    /// the vector that the program has written at [`Exchange::partial`] and that
    /// of the other card. The program is then run by [`ExchangeLink::run`].
    ///
    /// # Errors
    /// As [`exchange_sum_args`]; [`Error::Limit`] when the program is full.
    pub fn exchange_sum(&mut self, exchange: &Exchange, output: u64) -> Result<()> {
        let args = exchange_sum_args(
            self.launcher.n_shires,
            exchange.partial,
            exchange.incoming,
            output,
            exchange.length,
            exchange.spent,
        )?;
        self.push(DecodeOperator::ExchangeSum, &args, None)?;
        self.exchanges.push(*exchange);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x80_0000_0000;

    #[test]
    fn messages_of_an_exchange_are_disjoint() {
        let build = |incoming, output, spent| {
            exchange_sum_args(32, BASE, incoming, output, 2048, Some((spent, 2048)))
        };
        let args = build(BASE + 0x2000, BASE + 0x4000, BASE + 0x6000).unwrap();
        assert_eq!((args.length, args.spent_length), (2048, 2048));
        for (incoming, output, spent) in [
            (0x1000, 0x4000, 0x6000),
            (0x2000, 0x3fc0, 0x6000),
            (0x2000, 0x4000, 0x0000),
            (0x2000, 0x4000, 0x5fc0),
        ] {
            assert!(build(BASE + incoming, BASE + output, BASE + spent).is_err());
        }
        assert!(exchange_sum_args(32, BASE, BASE + 0x2000, BASE + 0x4000, 40, None).is_err());
    }

    #[test]
    fn a_message_is_complete_without_absent_words() {
        let mut bytes = vec![0_u8; 128];
        assert!(is_complete(&bytes));
        // The canonical NaN is data.
        bytes[60..64].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(is_complete(&bytes));
        bytes[124..].fill(0xff);
        assert!(!is_complete(&bytes));
    }

    #[test]
    fn peers_receive_the_messages_of_the_other_end() {
        let (first, second) = ExchangePeer::pair();
        let limit = Duration::from_secs(1);
        first.send(0, &[1.5, -2.0]).unwrap();
        second.send(0, &[3.0]).unwrap();
        assert_eq!(second.receive(0, limit).unwrap(), [1.5, -2.0]);
        assert_eq!(first.receive(0, limit).unwrap(), [3.0]);
        assert!(first.try_receive(1).unwrap().is_none());
        second.send(2, &[0.0]).unwrap();
        assert!(first.try_receive(1).is_err());
        drop(second);
        assert!(first.try_receive(1).is_err());
    }
}
