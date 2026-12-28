//! Inline BLAKE3 nodes for Quasar. Keep Ark's original Vec<u8> wire format.
use ark_crypto_primitives::crh::CRHScheme;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_serialize::{Compress, Read, SerializationError, Valid, Validate, Write};
#[cfg(feature = "parallel")]
use ark_std::boxed::Box;
use ark_std::{borrow::Borrow, marker::PhantomData, rand::RngCore, vec::Vec};
#[cfg(feature = "parallel")]
use core::any::{Any, TypeId};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// A 32-byte digest stored inline. Encoding includes the original length prefix.
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq, Hash)]
pub struct QuasarDigest([u8; 32]);

impl AsRef<[u8]> for QuasarDigest {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}
impl From<QuasarDigest> for Vec<u8> {
    fn from(value: QuasarDigest) -> Vec<u8> {
        value.0.to_vec()
    }
}
impl From<Vec<u8>> for QuasarDigest {
    fn from(value: Vec<u8>) -> Self {
        Self(value.try_into().expect("BLAKE3 digest length"))
    }
}
impl CanonicalSerialize for QuasarDigest {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        mode: Compress,
    ) -> Result<(), SerializationError> {
        32u64.serialize_with_mode(&mut writer, mode)?;
        writer.write_all(&self.0)?;
        Ok(())
    }
    fn serialized_size(&self, _: Compress) -> usize {
        8 + 32
    }
}
impl Valid for QuasarDigest {
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}
impl CanonicalDeserialize for QuasarDigest {
    fn deserialize_with_mode<R: Read>(
        mut r: R,
        mode: Compress,
        v: Validate,
    ) -> Result<Self, SerializationError> {
        if u64::deserialize_with_mode(&mut r, mode, v)? != 32 {
            return Err(SerializationError::InvalidData);
        }
        let mut bytes = [0; 32];
        r.read_exact(&mut bytes)?;
        Ok(Self(bytes))
    }
}

/// Canonical field elements concatenated without a vector header.
pub struct QuasarHasher<F>(PhantomData<F>);

impl<F: PrimeField> CRHScheme for QuasarHasher<F> {
    type Input = Vec<F>;
    type Output = QuasarDigest;
    type Parameters = ();
    fn setup<R: RngCore>(_: &mut R) -> Result<(), ark_crypto_primitives::Error> {
        Ok(())
    }
    fn evaluate<T: Borrow<Vec<F>>>(
        _: &(),
        input: T,
    ) -> Result<Self::Output, ark_crypto_primitives::Error> {
        let mut h = blake3::Hasher::new();
        let mut bytes = Vec::new();
        for x in input.borrow() {
            bytes.clear();
            x.serialize_compressed(&mut bytes)?;
            h.update(&bytes);
        }
        Ok(QuasarDigest(*h.finalize().as_bytes()))
    }
}

// An M127 pair occupies exactly 32 bytes. Never extend this input to a full block.
#[cfg(feature = "parallel")]
#[inline]
fn pair<F: PrimeField>(x: &[F]) -> QuasarDigest {
    let mut bytes = [0u8; 32];
    let mut w = bytes.as_mut_slice();
    x[0].serialize_compressed(&mut w).unwrap();
    x[1].serialize_compressed(&mut w).unwrap();
    debug_assert!(w.is_empty());
    QuasarDigest(*blake3::hash(&bytes).as_bytes())
}

#[cfg(feature = "parallel")]
fn parents(nodes: &[QuasarDigest]) -> Vec<QuasarDigest> {
    const IV: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    const LANES: usize = 16;
    const START: u8 = 1;
    const END_ROOT: u8 = 2 | 8;
    let batch = |chunk: &[QuasarDigest]| {
        let mut bytes = [[0u8; 64]; LANES];
        let mut out = [[0u8; 32]; LANES];
        for (p, buf) in chunk.chunks_exact(2).zip(&mut bytes) {
            buf[..32].copy_from_slice(&p[0].0);
            buf[32..].copy_from_slice(&p[1].0);
        }
        blake3::platform::Platform::detect().hash_many(
            &bytes.each_ref(),
            &IV,
            0,
            blake3::IncrementCounter::No,
            0,
            START,
            END_ROOT,
            out.as_flattened_mut(),
        );
        out.map(QuasarDigest)
    };
    if nodes.len() < 2 * LANES {
        return nodes
            .chunks_exact(2)
            .map(|p| {
                let bytes = [p[0].0, p[1].0];
                QuasarDigest(*blake3::hash(bytes.as_flattened()).as_bytes())
            })
            .collect();
    }
    debug_assert!(nodes.len().is_power_of_two());
    nodes
        .par_chunks_exact(2 * LANES)
        .with_min_len(32)
        .map(batch)
        .collect::<Vec<_>>()
        .into_flattened()
}

// The typed downcast is once per tree. Other commitments keep their own CRH.
#[cfg(feature = "parallel")]
pub(in crate::linear_codes) fn try_tree<F: PrimeField, H: CRHScheme + 'static>(
    values: &[F],
) -> Option<Vec<Vec<H::Output>>> {
    if TypeId::of::<H>() != TypeId::of::<QuasarHasher<F>>()
        || values.len() < 2
        || !values.len().is_power_of_two()
        || values[0].compressed_size() != 16
    {
        return None;
    }
    let mut layers: Vec<Vec<QuasarDigest>> = vec![values
        .par_chunks_exact(2)
        .with_min_len(512)
        .map(pair)
        .collect()];
    while layers.last().unwrap().len() > 1 {
        layers.push(parents(layers.last().unwrap()));
    }
    let result: Box<dyn Any> = Box::new(layers);
    Some(
        *result
            .downcast::<Vec<Vec<H::Output>>>()
            .expect("checked CRH type"),
    )
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;

    #[test]
    fn wire_and_parents() {
        let nodes = (0..512)
            .map(|i| QuasarDigest([i as u8; 32]))
            .collect::<Vec<_>>();
        for n in [2, 4, 16, 32, 64, 512] {
            for (p, hash) in nodes[..n].chunks_exact(2).zip(parents(&nodes[..n])) {
                let bytes = [p[0].0, p[1].0];
                assert_eq!(&hash.0, blake3::hash(bytes.as_flattened()).as_bytes());
                let mut vec = vec![];
                let mut fixed = vec![];
                hash.0.to_vec().serialize_compressed(&mut vec).unwrap();
                hash.serialize_compressed(&mut fixed).unwrap();
                assert_eq!(vec, fixed);
                assert_eq!(
                    QuasarDigest::deserialize_compressed(vec.as_slice()).unwrap(),
                    hash
                );
                vec[0] = 31;
                assert!(QuasarDigest::deserialize_compressed(vec.as_slice()).is_err());
            }
        }
    }
}
