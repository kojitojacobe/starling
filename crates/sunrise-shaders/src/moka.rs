//! Starling: the `.moka` container: a few named chunks and a checksum over all of them. A
//! `.material.moka` of a [`crate::coffee`] pack is one (`META`, `SRCE`), and so is a kept
//! translation ([`crate::translations`], `IRNG`).
//!
//! Little-endian: `MOKA`, the major and minor version (u16 each), the number of chunks (u32), the
//! SHA-256 of the rest; then for each chunk its tag, its codec (u32, [`RAW`] or [`ZLIB`]), its
//! offset, stored size and size (u64 each); then the data. A minor version only adds chunks.

use std::collections::BTreeMap;
use std::io::Read;

use sha2::{Digest, Sha256};

pub type Tag = [u8; 4];

const MAGIC: &[u8; 4] = b"MOKA";
const VERSION: [u16; 2] = [0, 1];
const RAW: u32 = 0;
const ZLIB: u32 = 1;
const HEADER: usize = 44;
const ENTRY: usize = 32;
const MAX_CHUNKS: usize = 64;
/// The largest chunk, unpacked.
pub const MAX_CHUNK: u64 = 64 << 20;

/// A container of one chunk, stored as it is.
pub fn write(tag: &Tag, data: &[u8]) -> Vec<u8> {
    let size = data.len() as u64;
    let mut rest = Vec::with_capacity(ENTRY + data.len());
    rest.extend_from_slice(tag);
    rest.extend_from_slice(&RAW.to_le_bytes());
    for field in [(HEADER + ENTRY) as u64, size, size] {
        rest.extend_from_slice(&field.to_le_bytes());
    }
    rest.extend_from_slice(data);
    seal(1, &rest)
}

/// The header of `chunks` chunks over `rest`, their table and data, and `rest`.
fn seal(chunks: u32, rest: &[u8]) -> Vec<u8> {
    let mut file = Vec::with_capacity(HEADER + rest.len());
    file.extend_from_slice(MAGIC);
    file.extend(VERSION.iter().flat_map(|v| v.to_le_bytes()));
    file.extend_from_slice(&chunks.to_le_bytes());
    file.extend_from_slice(&Sha256::digest(rest));
    file.extend_from_slice(rest);
    file
}

fn number<const N: usize>(file: &[u8], at: usize) -> Option<[u8; N]> {
    file.get(at..at.checked_add(N)?)?.try_into().ok()
}

/// The chunks of `file`, checked whole; the error says what is wrong with it.
pub fn read(file: &[u8]) -> Result<BTreeMap<Tag, Vec<u8>>, &'static str> {
    const SHORT: &str = "is cut short";
    if !file.starts_with(MAGIC) {
        return Err("is not a .moka file");
    }
    let rest = file.get(HEADER..).ok_or(SHORT)?;
    if u16::from_le_bytes(number(file, 4).ok_or(SHORT)?) != VERSION[0] {
        return Err("is of another version of the format");
    }
    if file[12..HEADER] != *Sha256::digest(rest) {
        return Err("is damaged (its checksum differs)");
    }
    let count = u32::from_le_bytes(number(file, 8).ok_or(SHORT)?) as usize;
    if count > MAX_CHUNKS {
        return Err("has too many chunks");
    }
    let mut chunks = BTreeMap::new();
    for at in (0..count).map(|n| HEADER + n * ENTRY) {
        let tag: Tag = number(file, at).ok_or(SHORT)?;
        let codec = u32::from_le_bytes(number(file, at + 4).ok_or(SHORT)?);
        let field = |n: usize| {
            number(file, at + 8 + n * 8)
                .map(u64::from_le_bytes)
                .ok_or(SHORT)
        };
        let (offset, stored, size) = (field(0)?, field(1)?, field(2)?);
        if size > MAX_CHUNK {
            return Err("has a chunk too large");
        }
        let end = offset.checked_add(stored).ok_or(SHORT)?;
        let data = (usize::try_from(offset).ok().zip(usize::try_from(end).ok()))
            .and_then(|(from, to)| file.get(from..to))
            .ok_or(SHORT)?;
        let data = match codec {
            RAW => data.to_vec(),
            ZLIB => {
                let mut out = Vec::new();
                flate2::read::ZlibDecoder::new(data)
                    .take(size + 1)
                    .read_to_end(&mut out)
                    .map_err(|_| "has a chunk that doesn't unpack")?;
                out
            }
            _ => return Err("has a chunk packed in an unknown way"),
        };
        if data.len() as u64 != size || chunks.insert(tag, data).is_some() {
            return Err("has a chunk that isn't what its table says");
        }
    }
    Ok(chunks)
}

/// A container of `chunks`, for the tests of what reads one.
#[cfg(test)]
pub(crate) fn write_all(chunks: &[(&Tag, &[u8])]) -> Vec<u8> {
    let (mut table, mut data) = (Vec::new(), Vec::new());
    for (tag, bytes) in chunks {
        let offset = HEADER + ENTRY * chunks.len() + data.len();
        table.extend_from_slice(*tag);
        table.extend_from_slice(&RAW.to_le_bytes());
        for field in [offset, bytes.len(), bytes.len()] {
            table.extend_from_slice(&(field as u64).to_le_bytes());
        }
        data.extend_from_slice(bytes);
    }
    table.extend(data);
    seal(chunks.len() as u32, &table)
}
