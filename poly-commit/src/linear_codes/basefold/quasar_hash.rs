//! Quasar only. BLAKE3 for Fiat-Shamir and Merkle nodes, BLAKE3 XOF for public points.
use ark_crypto_primitives::crh::CRHScheme;
use ark_ff::PrimeField;
use ark_std::vec::Vec;

pub(crate) const QUASAR: bool = true;

#[derive(Clone, Debug, Default)]
pub(crate) struct Transcript {
    state: blake3::Hasher,
}

impl Transcript {
    pub(crate) fn absorb_field<F: PrimeField>(&mut self, field: &F) {
        self.state.update(&zktools_field_repr(field));
    }

    pub(crate) fn absorb_fields<F: PrimeField>(&mut self, fields: &[F]) {
        for field in fields {
            self.absorb_field(field);
        }
    }

    pub(crate) fn squeeze_challenge<F: PrimeField>(&mut self) -> F {
        let hash = self.state.finalize();
        self.state.reset().update(hash.as_bytes());
        F::from_le_bytes_mod_order(hash.as_bytes())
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
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"quasar-basefold-table-blake3-v1");
        hasher.update(&(level as u64).to_le_bytes());
        hasher.update(&(index as u64).to_le_bytes());
        hasher.update(&attempt.to_le_bytes());
        let mut digest = [0u8; 64];
        hasher.finalize_xof().fill(&mut digest);
        let point = F::from_le_bytes_mod_order(&digest);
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
    let mut hasher = blake3::Hasher::new();
    hasher.update(left.as_ref());
    hasher.update(right.as_ref());
    H::Output::from(hasher.finalize().as_bytes().to_vec())
}
