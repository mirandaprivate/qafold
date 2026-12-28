//! Original BaseFold suite for the existing zktools-compatible adapters.
use ark_crypto_primitives::crh::CRHScheme;
use ark_ff::PrimeField;
use ark_std::vec::Vec;
use blake2::Blake2b;
use digest::{
    consts::{U32, U64},
    Digest, FixedOutputReset,
};

pub(crate) const QUASAR: bool = false;

#[derive(Clone, Debug, Default)]
pub(crate) struct Transcript {
    state: Blake2b<U32>,
}

impl Transcript {
    pub(crate) fn absorb_field<F: PrimeField>(&mut self, field: &F) {
        Digest::update(&mut self.state, zktools_field_repr(field));
    }

    pub(crate) fn absorb_fields<F: PrimeField>(&mut self, fields: &[F]) {
        for field in fields {
            self.absorb_field(field);
        }
    }

    pub(crate) fn squeeze_challenge<F: PrimeField>(&mut self) -> F {
        let hash = self.state.finalize_fixed_reset();
        Digest::update(&mut self.state, hash.as_slice());
        F::from_le_bytes_mod_order(hash.as_ref())
    }

    pub(crate) fn squeeze_challenges<F: PrimeField>(&mut self, count: usize) -> Vec<F> {
        (0..count).map(|_| self.squeeze_challenge()).collect()
    }
}

fn zktools_field_repr<F: PrimeField>(field: &F) -> Vec<u8> {
    let mut bytes = Vec::new();
    for limb in field.into_bigint().as_ref() {
        bytes.extend_from_slice(&limb.to_le_bytes());
    }
    bytes.truncate((F::MODULUS_BIT_SIZE as usize + 7) / 8);
    bytes
}

pub(crate) fn deterministic_table_point<F: PrimeField>(level: usize, index: usize) -> F {
    let mut attempt = 0u64;
    loop {
        let mut hasher = Blake2b::<U64>::new();
        hasher.update(b"poly-commit-basefold-deterministic-table-v1");
        hasher.update((level as u64).to_le_bytes());
        hasher.update((index as u64).to_le_bytes());
        hasher.update(attempt.to_le_bytes());
        let digest = hasher.finalize();
        let point = F::from_le_bytes_mod_order(digest.as_ref());
        if !point.is_zero() {
            return point;
        }
        attempt = attempt.wrapping_add(1);
    }
}

pub(crate) fn hash_outputs<H>(left: &H::Output, right: &H::Output) -> H::Output
where
    H: CRHScheme,
    H::Output: AsRef<[u8]> + From<Vec<u8>>,
{
    use blake2::{Blake2s256, Digest};

    let mut hasher = Blake2s256::new();
    hasher.update(left.as_ref());
    hasher.update(right.as_ref());
    H::Output::from(hasher.finalize().to_vec())
}
