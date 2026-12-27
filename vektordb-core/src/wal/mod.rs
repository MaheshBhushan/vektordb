//! Write-ahead log.
//!
//! Record framing:
//!   [len: u32][crc32: u32][payload: len bytes]
//!   payload = [lsn: u64][op: u8][op body]
//! CRC covers the payload. Recovery walks records until EOF and then has to
//! decide, for anything that isn't a clean record, whether it is *torn* or
//! *corrupt* — because the two have opposite correct responses:
//!
//! - **Torn**: the bad frame is the last thing in the file. A crash mid-write
//!   can leave a partial header, a partial payload, or (if the page cache
//!   persisted sectors out of order) a full-length frame with garbage inside.
//!   None of it was ever acked, because an ack happens only after fdatasync.
//!   Truncating is correct and lossless.
//! - **Corrupt**: the bad frame has intact-looking data *after* it, so it was
//!   fully written and fsynced — it was acked — and something later damaged
//!   it. Truncating here would silently destroy every acked record that
//!   follows, permanently. So this is an error, and recovery refuses to open.
//!
//! Earlier versions treated both cases as a torn tail, which meant one
//! flipped bit mid-log silently dropped every record after it and then wrote
//! the truncation to disk.
//!
//! **Batches** ([`Wal::begin_batch`]): many records written under one sync.
//! Until that sync the disk may persist the batch's pages in any order, so a
//! power loss can leave damaged frames with intact-looking frames after
//! them. A batch therefore starts with a begin marker, synced before any of
//! its records is written, that gives the byte length of the batch. Recovery
//! checks the declared region as a whole:
//!
//! - every record intact (consecutive LSNs, filling the region exactly): kept;
//! - damaged, and the file ends at or before the region's end: nothing was
//!   written after the batch, so its sync may not have completed and the
//!   caller was not told it succeeded. Marker and batch are truncated;
//! - damaged, and the file continues past the region: later records were
//!   only written after the batch's sync returned, so the batch was
//!   acknowledged. Corruption; recovery refuses to open.
//!
//! The one case this cannot tell apart is an acknowledged batch, last in the
//! log, damaged later: it is dropped like an unacknowledged one.
//!
//! Ops: only `Insert` in v1 (HNSW deletion is future work), plus the
//! checkpoint watermark living in the snapshot file, not the log. The batch
//! marker is internal to this module and never returned by recovery.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::{Error, Result};

const OP_INSERT: u8 = 1;
/// Batch begin marker. Payload: [lsn of the first record][op][bytes: u64],
/// where `bytes` is the length of the record frames that follow.
const OP_BATCH: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncPolicy {
    /// fdatasync after every record: an acked insert survives any crash.
    Always,
    /// No explicit sync (bulk loads where the caller checkpoints at the end).
    Never,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    Insert { id: u64, vector: Vec<f32> },
}

pub struct Wal {
    file: File,
    policy: SyncPolicy,
    next_lsn: u64,
    poisoned: bool,
    /// Bytes still owed to the open batch, if any.
    batch_left: Option<u64>,
}

/// Frame length of an `Insert` record with a `dim`-float vector.
fn insert_frame_len(dim: usize) -> Option<u64> {
    (dim as u64).checked_mul(4)?.checked_add(8 + 21)
}

impl Wal {
    /// Open (or create) the log, scan it for intact records, truncate any
    /// torn tail, and return the WAL positioned for appending together with
    /// the surviving records.
    pub fn open<P: AsRef<Path>>(path: P, policy: SyncPolicy) -> Result<(Self, Vec<(u64, WalOp)>)> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        let mut records = Vec::new();
        let mut good_end: u64 = 0;
        let mut next_lsn: u64 = 0;
        {
            let len = file.metadata()?.len();
            let mut reader = BufReader::new(&mut file);
            loop {
                match read_record(&mut reader, len, good_end) {
                    Step::Record { consumed, lsn, op } => {
                        good_end += consumed;
                        let following = lsn
                            .checked_add(1)
                            .ok_or_else(|| Error::Corrupt("wal: LSN overflow".into()))?;
                        next_lsn = next_lsn.max(following);
                        records.push((lsn, op));
                    }
                    Step::Begin {
                        consumed,
                        lsn,
                        bytes,
                    } => {
                        let start = good_end + consumed;
                        let end = start
                            .checked_add(bytes)
                            .ok_or_else(|| Error::Corrupt("wal: batch length overflow".into()))?;
                        let first = records.len();
                        let mut pos = start;
                        while pos < end {
                            let expected = lsn.checked_add((records.len() - first) as u64);
                            match read_record(&mut reader, end.min(len), pos) {
                                Step::Record {
                                    consumed,
                                    lsn: got,
                                    op,
                                } if Some(got) == expected => {
                                    pos += consumed;
                                    records.push((got, op));
                                }
                                _ => break,
                            }
                        }
                        if pos == end {
                            good_end = end;
                            if let Some(&(last, _)) = records[first..].last() {
                                let following = last.checked_add(1).ok_or_else(|| {
                                    Error::Corrupt("wal: LSN overflow".into())
                                })?;
                                next_lsn = next_lsn.max(following);
                            }
                            continue;
                        }
                        records.truncate(first);
                        if len > end {
                            return Err(Error::Corrupt(format!(
                                "wal: damaged batch at byte offset {good_end}, after {first} \
                                 intact record(s), with data after it; the batch was \
                                 acknowledged. Refusing to truncate."
                            )));
                        }
                        // Nothing after the batch: its sync never completed.
                        // Drop the marker and the whole batch.
                        break;
                    }
                    Step::Stopped(Stop::Eof) | Step::Stopped(Stop::Torn) => break,
                    Step::Stopped(Stop::Corrupt(why)) => {
                        // A complete invalid frame may already have been
                        // acknowledged. Never turn ambiguity into data loss.
                        return Err(Error::Corrupt(format!(
                            "wal: {why} at byte offset {good_end}, after {} intact \
                             record(s); the frame is complete but invalid and may \
                             have been acknowledged. Refusing to truncate.",
                            records.len()
                        )));
                    }
                }
            }
        }
        if file.metadata()?.len() > good_end {
            file.set_len(good_end)?; // drop the torn tail
            file.sync_data()?;
        }
        file.seek(SeekFrom::Start(good_end))?;
        Ok((
            Self {
                file,
                policy,
                next_lsn,
                poisoned: false,
                batch_left: None,
            },
            records,
        ))
    }

    pub fn next_lsn(&self) -> u64 {
        self.next_lsn
    }

    pub fn ensure_healthy(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::Corrupt(
                "WAL is unavailable after an I/O failure; reopen the database".into(),
            ));
        }
        Ok(())
    }

    /// Floor the LSN counter. Called with the snapshot watermark on open:
    /// after a checkpoint resets the log, the counter survives only in
    /// memory, so a crash-then-reopen would otherwise restart LSNs at 0 —
    /// below the watermark — and the *next* recovery would skip those
    /// records as "already covered by the snapshot", silently dropping
    /// acked inserts. (Found by the SIGKILL harness.)
    pub fn ensure_lsn_at_least(&mut self, min: u64) {
        self.next_lsn = self.next_lsn.max(min);
    }

    /// Append one record. Returns its LSN after the configured sync — once
    /// this returns under `SyncPolicy::Always`, the record is durable.
    pub fn append(&mut self, op: &WalOp) -> Result<u64> {
        let lsn = self.append_unsynced(op)?;
        self.commit()?;
        Ok(lsn)
    }

    /// Start a batch of `rows` inserts of `dim` floats, to be written with
    /// [`Wal::append_unsynced`] and finished by [`Wal::commit`]. Writes the
    /// begin marker and, under `SyncPolicy::Always`, syncs it before any
    /// record of the batch is written, so recovery can tell an unfinished
    /// batch from damage to acknowledged records. Two syncs per batch.
    pub fn begin_batch(&mut self, rows: usize, dim: usize) -> Result<()> {
        self.ensure_healthy()?;
        if self.batch_left.is_some() {
            return Err(Error::InvalidArgument("WAL batch already open".into()));
        }
        let bytes = insert_frame_len(dim)
            .and_then(|frame| frame.checked_mul(rows as u64))
            .ok_or_else(|| Error::InvalidArgument("WAL batch is too large".into()))?;
        let mut payload = Vec::with_capacity(17);
        payload.extend_from_slice(&self.next_lsn.to_le_bytes());
        payload.push(OP_BATCH);
        payload.extend_from_slice(&bytes.to_le_bytes());
        self.write_frame(&payload)?;
        self.commit()?;
        self.batch_left = Some(bytes);
        Ok(())
    }

    /// Append one record without syncing. The record is *not* durable until a
    /// later [`Wal::commit`] returns; used to group a batch under one sync.
    pub fn append_unsynced(&mut self, op: &WalOp) -> Result<u64> {
        self.ensure_healthy()?;
        let lsn = self.next_lsn;
        let mut payload = Vec::with_capacity(64);
        payload.extend_from_slice(&lsn.to_le_bytes());
        match op {
            WalOp::Insert { id, vector } => {
                payload.push(OP_INSERT);
                payload.extend_from_slice(&id.to_le_bytes());
                let dim = u32::try_from(vector.len())
                    .map_err(|_| Error::InvalidArgument("WAL vector is too large".into()))?;
                payload.extend_from_slice(&dim.to_le_bytes());
                for x in vector {
                    payload.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        if let Some(left) = self.batch_left {
            // A record that doesn't fit the declared batch would make
            // recovery misread the log; refuse it before writing anything.
            match left.checked_sub(8 + payload.len() as u64) {
                Some(rest) => self.batch_left = Some(rest),
                None => {
                    self.poisoned = true;
                    return Err(Error::InvalidArgument(
                        "WAL record does not fit the open batch".into(),
                    ));
                }
            }
        }
        self.write_frame(&payload)?;
        self.next_lsn += 1;
        Ok(lsn)
    }

    fn write_frame(&mut self, payload: &[u8]) -> Result<()> {
        let crc = crc32fast::hash(payload);
        let mut frame = Vec::with_capacity(8 + payload.len());
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| Error::InvalidArgument("WAL record is too large".into()))?;
        frame.extend_from_slice(&payload_len.to_le_bytes());
        frame.extend_from_slice(&crc.to_le_bytes());
        frame.extend_from_slice(payload);
        if let Err(e) = self.file.write_all(&frame) {
            self.poisoned = true;
            return Err(e.into());
        }
        Ok(())
    }

    /// Make every record appended so far durable, if the policy asks for it
    /// (`SyncPolicy::Always`): one `fdatasync` covers any number of
    /// [`Wal::append_unsynced`] records. Closes an open batch; a batch with
    /// fewer bytes written than declared poisons the WAL, because later
    /// records would land inside its declared region. Reopening drops it.
    pub fn commit(&mut self) -> Result<()> {
        if let Some(left) = self.batch_left.take() {
            if left != 0 {
                self.poisoned = true;
                return Err(Error::Corrupt(
                    "WAL batch ended early; reopen the database".into(),
                ));
            }
        }
        if self.policy != SyncPolicy::Always {
            return Ok(());
        }
        self.ensure_healthy()?;
        if let Err(e) = self.file.sync_data() {
            self.poisoned = true;
            return Err(e.into());
        }
        Ok(())
    }

    /// Discard all records (called after a checkpoint made them redundant).
    /// LSNs keep increasing across resets so the snapshot watermark stays
    /// unambiguous.
    pub fn reset(&mut self) -> Result<()> {
        self.ensure_healthy()?;
        let reset = self
            .file
            .set_len(0)
            .and_then(|_| self.file.seek(SeekFrom::Start(0)).map(|_| ()))
            .and_then(|_| self.file.sync_data());
        if let Err(error) = reset {
            self.poisoned = true;
            return Err(error.into());
        }
        Ok(())
    }

    pub fn sync(&mut self) -> Result<()> {
        self.ensure_healthy()?;
        if let Err(error) = self.file.sync_data() {
            self.poisoned = true;
            return Err(error.into());
        }
        Ok(())
    }
}

/// Why the recovery walk stopped at `pos`.
enum Stop {
    /// Clean end of the log.
    Eof,
    /// Incomplete frame at the end of the file: a crash mid-write. Safe to
    /// truncate because `sync_data` could not have completed for this frame.
    Torn,
    /// A complete frame that fails structural or checksum validation.
    Corrupt(&'static str),
}

enum Step {
    Record { consumed: u64, lsn: u64, op: WalOp },
    Begin { consumed: u64, lsn: u64, bytes: u64 },
    Stopped(Stop),
}

/// Read one record starting at `pos`, or explain why we can't.
fn read_record<R: Read>(reader: &mut R, file_len: u64, pos: u64) -> Step {
    use Step::{Record, Stopped};

    if pos == file_len {
        return Stopped(Stop::Eof);
    }
    if pos + 8 > file_len {
        return Stopped(Stop::Torn); // partial header
    }
    let mut head = [0u8; 8];
    if reader.read_exact(&mut head).is_err() {
        return Stopped(Stop::Torn);
    }
    let len = u32::from_le_bytes(head[0..4].try_into().unwrap()) as u64;
    let crc = u32::from_le_bytes(head[4..8].try_into().unwrap());

    // A length that can't be real means the header itself is damaged. We
    // can't trust it to tell us where this frame ends, so we can only ask
    // whether anything follows the header at all.
    if len < 9 {
        return Stopped(if pos + 8 == file_len {
            Stop::Torn
        } else {
            Stop::Corrupt("impossible record length")
        });
    }
    if pos + 8 + len > file_len {
        return Stopped(Stop::Torn); // payload truncated by the crash
    }

    // The frame is wholly inside the file. Any validation failure from here
    // is corruption, even at EOF: the frame may have been acknowledged.
    let damaged = |why: &'static str| Stopped(Stop::Corrupt(why));

    let mut payload = vec![0u8; len as usize];
    if reader.read_exact(&mut payload).is_err() {
        return Stopped(Stop::Torn);
    }
    if crc32fast::hash(&payload) != crc {
        return damaged("checksum mismatch");
    }
    let lsn = u64::from_le_bytes(payload[0..8].try_into().unwrap());
    let op = match payload[8] {
        OP_INSERT => {
            if payload.len() < 21 {
                return damaged("insert record too short");
            }
            let id = u64::from_le_bytes(payload[9..17].try_into().unwrap());
            let dim = u32::from_le_bytes(payload[17..21].try_into().unwrap()) as usize;
            if payload.len() != 21 + dim * 4 {
                return damaged("insert record length disagrees with its dim");
            }
            let vector = payload[21..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            WalOp::Insert { id, vector }
        }
        OP_BATCH => {
            if payload.len() != 17 {
                return damaged("batch marker has the wrong length");
            }
            return Step::Begin {
                consumed: 8 + len,
                lsn,
                bytes: u64::from_le_bytes(payload[9..17].try_into().unwrap()),
            };
        }
        _ => return damaged("unknown op tag"),
    };
    Record {
        consumed: 8 + len,
        lsn,
        op,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(id: u64) -> WalOp {
        WalOp::Insert {
            id,
            vector: vec![id as f32; 8],
        }
    }

    #[test]
    fn append_reopen_replay() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        {
            let (mut wal, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
            assert!(recs.is_empty());
            for i in 0..50 {
                assert_eq!(wal.append(&op(i)).unwrap(), i);
            }
        }
        let (wal, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(recs.len(), 50);
        assert_eq!(wal.next_lsn(), 50);
        for (i, (lsn, o)) in recs.iter().enumerate() {
            assert_eq!(*lsn, i as u64);
            assert_eq!(*o, op(i as u64));
        }
    }

    const COMMITTED: u64 = 3;
    const BATCH: u64 = 8;

    /// `COMMITTED` single records, then a committed batch of `BATCH`.
    /// Returns (end of the single records, end of the batch marker).
    fn batch_log(path: &Path) -> (u64, u64) {
        let (mut wal, _) = Wal::open(path, SyncPolicy::Always).unwrap();
        for i in 0..COMMITTED {
            wal.append(&op(i)).unwrap();
        }
        let committed_end = std::fs::metadata(path).unwrap().len();
        wal.begin_batch(BATCH as usize, 8).unwrap();
        let marker_end = std::fs::metadata(path).unwrap().len();
        for i in COMMITTED..COMMITTED + BATCH {
            assert_eq!(wal.append_unsynced(&op(i)).unwrap(), i);
        }
        wal.commit().unwrap();
        (committed_end, marker_end)
    }

    fn open_err(path: &Path) -> String {
        match Wal::open(path, SyncPolicy::Always) {
            Err(e) => e.to_string(),
            Ok((_, recs)) => panic!("damaged log opened with {} records", recs.len()),
        }
    }

    #[test]
    fn grouped_records_replay_after_one_commit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        batch_log(&path);
        let (wal, records) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(wal.next_lsn(), COMMITTED + BATCH);
        assert_eq!(records.len() as u64, COMMITTED + BATCH);
        for (i, (lsn, o)) in records.iter().enumerate() {
            assert_eq!((*lsn, o), (i as u64, &op(i as u64)));
        }
    }

    /// Power loss before the batch's final sync: the disk may have persisted
    /// any subset of the batch's blocks, the rest zeroed or garbage, with the
    /// file length anywhere from the marker's end up to the batch's full
    /// length. Every combination must open, keep the committed records, and
    /// drop the batch unless every byte of it made it.
    #[test]
    fn power_loss_in_unsynced_batch_drops_only_the_batch() {
        const BLOCK: usize = 64;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        let (committed_end, marker_end) = batch_log(&path);
        let original = std::fs::read(&path).unwrap();
        let start = marker_end as usize;
        let blocks = (original.len() - start).div_ceil(BLOCK);
        assert!(blocks >= 7, "batch should span several blocks");
        let mut lengths: Vec<usize> = (0..=blocks).map(|b| start + b * BLOCK).collect();
        *lengths.last_mut().unwrap() = original.len();
        let torn_marker: Vec<usize> = (committed_end as usize + 1..start).collect();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for damaged in 0u32..1 << blocks {
            for garbage in [false, true] {
                let extra = if damaged == 0 { &torn_marker[..] } else { &[] };
                for &len in lengths.iter().chain(extra) {
                    let mut bytes = original[..len].to_vec();
                    for b in (0..blocks).filter(|b| damaged & (1 << b) != 0) {
                        let lo = (start + b * BLOCK).min(len);
                        for byte in &mut bytes[lo..(start + (b + 1) * BLOCK).min(len)] {
                            seed = seed
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            *byte = if garbage { (seed >> 56) as u8 } else { 0 };
                        }
                    }
                    std::fs::write(&path, &bytes).unwrap();
                    let intact = bytes == original;
                    let (mut wal, recs) = Wal::open(&path, SyncPolicy::Always)
                        .unwrap_or_else(|e| panic!("blocks {damaged:#b}, len {len}: {e}"));
                    let expect = if intact { COMMITTED + BATCH } else { COMMITTED };
                    assert_eq!(recs.len() as u64, expect, "blocks {damaged:#b}, len {len}");
                    for (i, (lsn, o)) in recs.iter().enumerate() {
                        assert_eq!((*lsn, o), (i as u64, &op(i as u64)));
                    }
                    if !intact {
                        assert_eq!(std::fs::metadata(&path).unwrap().len(), committed_end);
                        assert_eq!(wal.append(&op(COMMITTED)).unwrap(), COMMITTED);
                    }
                }
            }
        }
    }

    /// Once anything follows a batch, the batch's final sync had returned:
    /// a damaged block anywhere in it (marker included) is corruption, not a
    /// torn tail, and the failed open leaves the file as it was.
    #[test]
    fn damaged_acknowledged_batch_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        let (committed_end, marker_end) = batch_log(&path);
        Wal::open(&path, SyncPolicy::Always)
            .unwrap()
            .0
            .append(&op(99))
            .unwrap();
        let original = std::fs::read(&path).unwrap();
        let batch_end = original.len() - insert_frame_len(8).unwrap() as usize;
        for at in (committed_end as usize..batch_end).step_by(16) {
            // Garbage only inside the region: a garbage length in the marker's
            // own header can point past EOF, which recovery has always read as
            // a torn tail (true of every frame, not specific to batches).
            for garbage in [false, at >= marker_end as usize] {
                let mut bytes = original.clone();
                for byte in &mut bytes[at..(at + 16).min(batch_end)] {
                    *byte = if garbage { !*byte } else { 0 };
                }
                std::fs::write(&path, &bytes).unwrap();
                let msg = open_err(&path);
                assert!(msg.contains("Refusing to truncate"), "byte {at}: {msg}");
                assert_eq!(std::fs::read(&path).unwrap(), bytes, "byte {at}");
            }
        }
    }

    /// A torn batch at the tail must not hide damage to records before it.
    #[test]
    fn damaged_record_before_a_torn_batch_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        let (committed_end, marker_end) = batch_log(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let rec_size = (committed_end / COMMITTED) as usize;
        bytes[rec_size + 12] ^= 0xFF; // committed record 1
        bytes[marker_end as usize..][..64].fill(0); // batch torn
        std::fs::write(&path, &bytes).unwrap();
        assert!(open_err(&path).contains("checksum mismatch"));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }

    /// A batch that ends with fewer records than declared poisons the WAL, so
    /// nothing is written inside its region; reopening drops it.
    #[test]
    fn short_batch_poisons_and_is_dropped_on_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        let before = {
            let (mut wal, _) = Wal::open(&path, SyncPolicy::Always).unwrap();
            wal.append(&op(0)).unwrap();
            let before = std::fs::metadata(&path).unwrap().len();
            wal.begin_batch(3, 8).unwrap();
            wal.append_unsynced(&op(1)).unwrap();
            wal.append_unsynced(&op(2)).unwrap();
            assert!(wal.commit().is_err());
            assert!(wal.append(&op(3)).is_err());
            before
        };
        let (_, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(recs, vec![(0, op(0))]);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), before);
    }

    #[test]
    fn torn_tail_is_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        {
            let (mut wal, _) = Wal::open(&path, SyncPolicy::Never).unwrap();
            for i in 0..10 {
                wal.append(&op(i)).unwrap();
            }
            wal.sync().unwrap();
        }
        // Chop bytes off the last record to simulate a crash mid-write.
        let full = std::fs::metadata(&path).unwrap().len();
        let f = OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(full - 7).unwrap();
        drop(f);

        let (mut wal, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(recs.len(), 9, "torn record must be dropped");
        // And the log keeps working after truncation.
        assert_eq!(wal.next_lsn(), 9);
        wal.append(&op(99)).unwrap();
        drop(wal);
        let (_, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(recs.len(), 10);
    }

    #[test]
    fn corrupted_middle_is_an_error_not_silent_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        {
            let (mut wal, _) = Wal::open(&path, SyncPolicy::Never).unwrap();
            for i in 0..10 {
                wal.append(&op(i)).unwrap();
            }
            wal.sync().unwrap();
        }
        let before = std::fs::read(&path).unwrap();
        // Flip a byte in record 5's payload. Records 6-9 sit after it, fully
        // written and fsynced, so they were acked.
        let mut bytes = before.clone();
        let rec_size = bytes.len() / 10;
        bytes[5 * rec_size + 12] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();

        let msg = match Wal::open(&path, SyncPolicy::Always) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("mid-log corruption must not be reported as success"),
        };
        assert!(msg.contains("checksum mismatch"), "unhelpful error: {msg}");
        assert!(
            msg.contains("Refusing to truncate"),
            "unhelpful error: {msg}"
        );

        // And the failed open must not have modified the file: the acked
        // records after the damage are still there to be recovered by hand.
        assert_eq!(
            std::fs::read(&path).unwrap().len(),
            bytes.len(),
            "a failed recovery must not truncate anything"
        );
    }

    #[test]
    fn corrupt_last_complete_record_is_not_truncated() {
        // A full frame may already have been acknowledged. Without a separate
        // commit marker, silently truncating it would turn corruption into
        // acknowledged data loss, so recovery must stop and preserve the log.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        {
            let (mut wal, _) = Wal::open(&path, SyncPolicy::Never).unwrap();
            for i in 0..10 {
                wal.append(&op(i)).unwrap();
            }
            wal.sync().unwrap();
        }
        let mut bytes = std::fs::read(&path).unwrap();
        let rec_size = bytes.len() / 10;
        let last = 9 * rec_size;
        bytes[last + 12] ^= 0xFF; // corrupt the tail frame's payload
        std::fs::write(&path, &bytes).unwrap();

        let before = std::fs::read(&path).unwrap();
        let msg = match Wal::open(&path, SyncPolicy::Always) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a corrupt complete tail record must be rejected"),
        };
        assert!(msg.contains("checksum mismatch"), "unhelpful error: {msg}");
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn reset_clears_but_lsn_advances() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("wal");
        let (mut wal, _) = Wal::open(&path, SyncPolicy::Always).unwrap();
        for i in 0..5 {
            wal.append(&op(i)).unwrap();
        }
        wal.reset().unwrap();
        assert_eq!(
            wal.append(&op(100)).unwrap(),
            5,
            "LSNs continue after reset"
        );
        drop(wal);
        let (_, recs) = Wal::open(&path, SyncPolicy::Always).unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].0, 5);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn write_failure_poisons_the_wal() {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/full")
            .unwrap();
        let mut wal = Wal {
            file,
            policy: SyncPolicy::Never,
            next_lsn: 0,
            poisoned: false,
            batch_left: None,
        };
        assert!(wal.append(&op(0)).is_err());
        let message = wal.append(&op(1)).unwrap_err().to_string();
        assert!(message.contains("reopen the database"));
    }
}
