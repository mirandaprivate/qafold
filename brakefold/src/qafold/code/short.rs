//! Bit-width-aware QAFold encoding over small prime fields.
//!
//! The top QA code is evaluated over the base field. Every group of extension
//! degree many encoded columns is packed into one extension-field column during
//! the first interleaved reduction. All lower QA levels then use the lifted
//! generator over the extension field.

use core::{
    array,
    fmt::Debug,
    ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use ark_std::rand::RngCore;
use p3_field::{
    extension::BinomialExtensionField, BasedVectorSpace, Field as P3Field, PackedFieldExtension,
    PackedValue, PrimeCharacteristicRing, PrimeField32, PrimeField64,
};
use p3_goldilocks::Goldilocks;
use p3_mersenne_31::{Mersenne31, PackedQM31, QM31};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::{
    brakefold::{
        queries_for_relative_distance, rf_extended_relative_distance, rf_layers_for_switch,
    },
    qafold::{
        qa_distance_bound_with_modulus_log2, qa_entropy_distance_bound_with_modulus_log2,
        QaDistanceBound, QaRfDistanceBound, QAFOLD_RECURSIVE_INDEX, QAFOLD_TOP_INDEX,
    },
};
use poly_commit::Error;

#[path = "distance.rs"]
mod distance;
#[path = "mersenne127.rs"]
mod mersenne127;
pub use mersenne127::{Mersenne127, Mersenne127Config};
pub use distance::{
    qa_nonzero_distance_bound, qa_nonzero_log2_failure_bound, NONZERO_QA_SECURITY_SLACK_BITS,
};

#[cfg(test)]
fn qafold_short_index_for_level<B: ShortBaseField>(level: usize, levels: usize) -> Result<usize, Error> {
    qafold_short_index_for_level_with_recursive_index::<B>(level, levels, QAFOLD_RECURSIVE_INDEX)
}

fn qafold_short_index_for_level_with_recursive_index<B: ShortBaseField>(
    level: usize, levels: usize, recursive_index: usize,
) -> Result<usize, Error> {
    if levels == 0 || level >= levels || !matches!(recursive_index, 2 | 4) {
        return Err(Error::EncodingError);
    }
    Ok(if levels - level <= B::TOP_HALF_RATE_LEVELS {
        QAFOLD_TOP_INDEX
    } else {
        recursive_index
    })
}

/// The quadratic extension used for Goldilocks challenges.
pub type GoldilocksExt2 = BinomialExtensionField<Goldilocks, 2>;

/// Fixed Decide setup strategy selected by the short base field.
///
/// This is deliberately a closed policy surface for the current short-field
/// implementations. It prevents a caller from selecting a commitment layout
/// that is inconsistent with the field-specific benchmark configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShortQaDecideSetupMode {
    /// The original random-foldable `T_j || H_j` setup commitment.
    RfV1,
    /// A direct lower-QA-code commitment to interleaved `H_j` columns.
    DirectInterleavedV1,
}

impl ShortQaDecideSetupMode {
    /// Stable domain-separation label for parameter and commitment digests.
    pub const fn domain_label(self) -> &'static [u8] {
        match self {
            Self::RfV1 => b"rf-v1",
            Self::DirectInterleavedV1 => b"direct-interleaved-v1",
        }
    }
}

/// Operations required by the QA WHT and pointwise products.
pub trait ShortFieldElement:
    Copy
    + Clone
    + Default
    + Debug
    + Eq
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + MulAssign
    + Neg<Output = Self>
    + 'static
{
    /// Additive identity.
    fn zero() -> Self;

    /// Multiplicative identity.
    fn one() -> Self;

    /// Applies independent butterflies; specialized backends may use SIMD.
    fn wht_butterflies(left: &mut [Self], right: &mut [Self], _simd: bool) {
        for (a, b) in left.iter_mut().zip(right) {
            let (x, y) = (*a, *b);
            *a = x + y;
            *b = x - y;
        }
    }
}

/// A small prime field together with its approximately 128-bit extension.
pub trait ShortBaseField: ShortFieldElement {
    /// Human-readable backend name.
    const NAME: &'static str;
    /// Prime modulus.
    const MODULUS: u128;
    /// Width of one canonical little-endian field encoding.
    const CANONICAL_BYTES: usize;
    /// Extension degree used by short QAFold.
    const EXTENSION_DEGREE: usize;
    /// Field-selected fixed setup strategy for recursive Decide.
    const DECIDE_SETUP_MODE: ShortQaDecideSetupMode;
    /// Uses the nonzero-frequency ensemble and finite-length bound of Appendix B.8.
    const NONZERO_QA_SAMPLING: bool = false;
    /// Number of largest levels forced to inverse rate two in an explicit mixed schedule.
    const TOP_HALF_RATE_LEVELS: usize = 1;
    /// Uses the finite-length QA guarantee for the RF proximity bound.
    const FINITE_LENGTH_PROXIMITY: bool = false;
    /// Extension field used after the first interleaved reduction.
    type Extension: ShortExtensionField<Self>;

    /// Reduces an integer into the base field.
    fn from_u64(value: u64) -> Self;

    /// Returns the canonical representative when it fits in 64 bits.
    /// Wide backends must reject out-of-range conversions instead of truncating.
    fn to_canonical_u64(self) -> u64;

    /// Constructs an element only when the integer is canonical.
    fn from_canonical_u64_checked(value: u64) -> Option<Self>;

    /// Returns the full canonical integer representative.
    fn to_canonical_u128(self) -> u128 {
        self.to_canonical_u64() as u128
    }

    /// Constructs an element from a full-width canonical representative.
    fn from_canonical_u128_checked(value: u128) -> Option<Self> {
        Self::from_canonical_u64_checked(u64::try_from(value).ok()?)
    }

    /// Encodes the modulus without changing historical short-field hash frames.
    fn canonical_modulus_bytes() -> Vec<u8> {
        if Self::MODULUS <= u64::MAX as u128 {
            (Self::MODULUS as u64).to_le_bytes().to_vec()
        } else {
            Self::MODULUS.to_le_bytes().to_vec()
        }
    }

    /// Samples uniformly from a hash block, rejecting a biased tail if needed.
    ///
    /// The short-field branch retains its original eight-byte rejection rule.
    fn from_uniform_bytes(input: &[u8]) -> Option<Self> {
        if Self::MODULUS <= u64::MAX as u128 {
            let candidate = u64::from_le_bytes(input.get(..8)?.try_into().ok()?) as u128;
            let range = 1u128 << 64;
            let acceptance_limit = range - range % Self::MODULUS;
            if candidate < acceptance_limit {
                Self::from_canonical_u128_checked(candidate % Self::MODULUS)
            } else {
                None
            }
        } else {
            let candidate = u128::from_le_bytes(input.get(..16)?.try_into().ok()?);
            let mask = u128::MAX >> Self::MODULUS.leading_zeros();
            Self::from_canonical_u128_checked(candidate & mask)
        }
    }

    /// Samples a uniformly distributed field element from a full-width source.
    fn sample_uniform<R: RngCore>(rng: &mut R) -> Self {
        loop {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&rng.next_u64().to_le_bytes());
            if Self::MODULUS > u64::MAX as u128 {
                bytes[8..].copy_from_slice(&rng.next_u64().to_le_bytes());
            }
            if let Some(value) = Self::from_uniform_bytes(&bytes) {
                return value;
            }
        }
    }

    /// Writes the fixed-width canonical little-endian encoding.
    fn write_canonical_bytes(self, output: &mut [u8]) -> Result<(), Error> {
        if output.len() != Self::CANONICAL_BYTES || Self::CANONICAL_BYTES > 8 {
            return Err(Error::EncodingError);
        }
        let encoded = self.to_canonical_u64().to_le_bytes();
        output.copy_from_slice(&encoded[..Self::CANONICAL_BYTES]);
        Ok(())
    }

    /// Decodes a fixed-width canonical little-endian encoding.
    fn from_canonical_bytes(input: &[u8]) -> Option<Self> {
        if input.len() != Self::CANONICAL_BYTES || Self::CANONICAL_BYTES > 8 {
            return None;
        }
        let mut encoded = [0u8; 8];
        encoded[..Self::CANONICAL_BYTES].copy_from_slice(input);
        Self::from_canonical_u64_checked(u64::from_le_bytes(encoded))
    }

    /// Returns the multiplicative inverse, or `None` for zero.
    fn try_inverse(self) -> Option<Self>;
}

/// Extension operations needed by the lifted QA encoder.
pub trait ShortExtensionField<B: ShortBaseField>: ShortFieldElement {
    /// Embeds one base-field element.
    fn from_base(value: B) -> Self;

    /// Folds the systematic prefix of a validated column-major base-field matrix
    /// when this backend has a suitable packed implementation.
    #[doc(hidden)]
    fn fold_base_columns(
        _entries: &[B],
        _column_stride: usize,
        _rows: usize,
        _weights: &[Self],
    ) -> Option<Vec<Self>> {
        None
    }

    /// Constructs one extension element in the fixed polynomial/tower basis.
    fn from_basis_coefficients_fn<F>(coefficient: F) -> Self
    where
        F: FnMut(usize) -> B;

    /// Returns coefficients in the canonical polynomial or tower basis.
    fn basis_coefficients(&self) -> &[B];

    /// Returns the fixed width of one canonical extension-field encoding.
    fn canonical_byte_len() -> usize {
        B::CANONICAL_BYTES * B::EXTENSION_DEGREE
    }

    /// Writes basis coefficients as fixed-width canonical base-field encodings.
    fn write_canonical_bytes(self, output: &mut [u8]) -> Result<(), Error> {
        if output.len() != Self::canonical_byte_len()
            || self.basis_coefficients().len() != B::EXTENSION_DEGREE
        {
            return Err(Error::EncodingError);
        }
        for (coefficient, bytes) in self
            .basis_coefficients()
            .iter()
            .zip(output.chunks_exact_mut(B::CANONICAL_BYTES))
        {
            coefficient.write_canonical_bytes(bytes)?;
        }
        Ok(())
    }

    /// Decodes canonical basis coefficients into one extension element.
    fn from_canonical_bytes(input: &[u8]) -> Option<Self> {
        if input.len() != Self::canonical_byte_len() {
            return None;
        }
        let coefficients = input
            .chunks_exact(B::CANONICAL_BYTES)
            .map(B::from_canonical_bytes)
            .collect::<Option<Vec<_>>>()?;
        Some(Self::from_basis_coefficients_fn(|index| {
            coefficients[index]
        }))
    }

    /// Multiplies by a scalar from the base field.
    fn mul_base(self, scalar: B) -> Self;

    /// Returns the multiplicative inverse, or `None` for zero.
    fn try_inverse(self) -> Option<Self>;
}

/// The 16-bit prime field with modulus `2^16 - 15`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct Prime65521(u16);

impl Prime65521 {
    const MODULUS_U32: u32 = 65_521;

    /// Creates a canonical field element.
    #[inline]
    pub const fn new(value: u32) -> Self {
        Self((value % Self::MODULUS_U32) as u16)
    }

    /// Returns the canonical integer representative.
    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    const fn reduce_u32(value: u32) -> u16 {
        let folded = (value & 0xffff) + 15 * (value >> 16);
        let folded = (folded & 0xffff) + 15 * (folded >> 16);
        if folded >= Self::MODULUS_U32 {
            (folded - Self::MODULUS_U32) as u16
        } else {
            folded as u16
        }
    }

    #[inline]
    fn pow_u64(mut self, mut exponent: u64) -> Self {
        let mut result = Self::one();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result *= self;
            }
            self *= self;
            exponent >>= 1;
        }
        result
    }
}

impl Add for Prime65521 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        let sum = u32::from(self.0) + u32::from(rhs.0);
        Self(if sum >= Self::MODULUS_U32 {
            (sum - Self::MODULUS_U32) as u16
        } else {
            sum as u16
        })
    }
}

impl AddAssign for Prime65521 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Prime65521 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(if self.0 >= rhs.0 {
            self.0 - rhs.0
        } else {
            (u32::from(self.0) + Self::MODULUS_U32 - u32::from(rhs.0)) as u16
        })
    }
}

impl SubAssign for Prime65521 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for Prime65521 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let product = u32::from(self.0) * u32::from(rhs.0);
        Self(Self::reduce_u32(product))
    }
}

impl MulAssign for Prime65521 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Neg for Prime65521 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        if self.0 == 0 {
            self
        } else {
            Self((Self::MODULUS_U32 - u32::from(self.0)) as u16)
        }
    }
}

impl ShortFieldElement for Prime65521 {
    #[inline]
    fn zero() -> Self {
        Self(0)
    }

    #[inline]
    fn one() -> Self {
        Self(1)
    }
}

impl ShortBaseField for Prime65521 {
    const NAME: &'static str = "Prime65521";
    const MODULUS: u128 = 65_521;
    const CANONICAL_BYTES: usize = 2;
    const EXTENSION_DEGREE: usize = 8;
    const DECIDE_SETUP_MODE: ShortQaDecideSetupMode = ShortQaDecideSetupMode::RfV1;
    type Extension = Prime65521Ext8;

    #[inline]
    fn from_u64(value: u64) -> Self {
        Self((value % Self::MODULUS as u64) as u16)
    }

    #[inline]
    fn to_canonical_u64(self) -> u64 {
        u64::from(self.0)
    }

    #[inline]
    fn from_canonical_u64_checked(value: u64) -> Option<Self> {
        ((value as u128) < Self::MODULUS).then(|| Self(value as u16))
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        (self != Self::zero()).then(|| self.pow_u64(Self::MODULUS as u64 - 2))
    }
}

/// The octic extension `F_65521[X] / (X^8 - 17)`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct Prime65521Ext8([Prime65521; 8]);

impl Prime65521Ext8 {
    const NON_RESIDUE: Prime65521 = Prime65521(17);
    const FROBENIUS_ROOT: Prime65521 = Prime65521(57_852);

    /// Creates an extension element from polynomial-basis coefficients.
    #[inline]
    pub const fn new(coefficients: [Prime65521; 8]) -> Self {
        Self(coefficients)
    }

    /// Returns the polynomial-basis coefficients.
    #[inline]
    pub const fn coefficients(self) -> [Prime65521; 8] {
        self.0
    }

    #[inline]
    fn frobenius(self) -> Self {
        let mut power = Prime65521::one();
        let mut result = [Prime65521::zero(); 8];
        for (target, coefficient) in result.iter_mut().zip(self.0) {
            *target = coefficient * power;
            power *= Self::FROBENIUS_ROOT;
        }
        Self(result)
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.0.iter().all(|value| *value == Prime65521::zero())
    }
}

impl Add for Prime65521Ext8 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(array::from_fn(|index| self.0[index] + rhs.0[index]))
    }
}

impl AddAssign for Prime65521Ext8 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for (left, right) in self.0.iter_mut().zip(rhs.0) {
            *left += right;
        }
    }
}

impl Sub for Prime65521Ext8 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(array::from_fn(|index| self.0[index] - rhs.0[index]))
    }
}

impl SubAssign for Prime65521Ext8 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        for (left, right) in self.0.iter_mut().zip(rhs.0) {
            *left -= right;
        }
    }
}

impl Mul for Prime65521Ext8 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let product = karatsuba_8(self.0, rhs.0);
        let mut reduced: [Prime65521; 8] = product[..8].try_into().unwrap();
        for degree in 8..15 {
            reduced[degree - 8] += product[degree] * Self::NON_RESIDUE;
        }
        Self(reduced)
    }
}

impl MulAssign for Prime65521Ext8 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Neg for Prime65521Ext8 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(self.0.map(Neg::neg))
    }
}

impl ShortFieldElement for Prime65521Ext8 {
    #[inline]
    fn zero() -> Self {
        Self([Prime65521::zero(); 8])
    }

    #[inline]
    fn one() -> Self {
        let mut coefficients = [Prime65521::zero(); 8];
        coefficients[0] = Prime65521::one();
        Self(coefficients)
    }
}

impl ShortExtensionField<Prime65521> for Prime65521Ext8 {
    #[inline]
    fn from_base(value: Prime65521) -> Self {
        let mut coefficients = [Prime65521::zero(); 8];
        coefficients[0] = value;
        Self(coefficients)
    }

    #[inline]
    fn from_basis_coefficients_fn<F>(mut coefficient: F) -> Self
    where
        F: FnMut(usize) -> Prime65521,
    {
        Self(array::from_fn(&mut coefficient))
    }

    #[inline]
    fn basis_coefficients(&self) -> &[Prime65521] {
        &self.0
    }

    #[inline]
    fn mul_base(self, scalar: Prime65521) -> Self {
        Self(self.0.map(|value| value * scalar))
    }

    fn try_inverse(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let mut product_of_conjugates = self.frobenius();
        for _ in 2..8 {
            product_of_conjugates = (product_of_conjugates * self).frobenius();
        }
        let norm = (self * product_of_conjugates).0[0];
        Some(product_of_conjugates.mul_base(norm.try_inverse()?))
    }
}

impl ShortFieldElement for Mersenne31 {
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn one() -> Self {
        Self::ONE
    }
}

impl ShortBaseField for Mersenne31 {
    const NAME: &'static str = "Mersenne31";
    const NONZERO_QA_SAMPLING: bool = true;
    const MODULUS: u128 = (1u128 << 31) - 1;
    const CANONICAL_BYTES: usize = 4;
    const EXTENSION_DEGREE: usize = 4;
    const DECIDE_SETUP_MODE: ShortQaDecideSetupMode = ShortQaDecideSetupMode::DirectInterleavedV1;
    type Extension = QM31;

    #[inline]
    fn from_u64(value: u64) -> Self {
        Self::new((value % Self::MODULUS as u64) as u32)
    }

    #[inline]
    fn to_canonical_u64(self) -> u64 {
        PrimeField32::as_canonical_u32(&self).into()
    }

    #[inline]
    fn from_canonical_u64_checked(value: u64) -> Option<Self> {
        ((value as u128) < Self::MODULUS).then(|| Self::new(value as u32))
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        P3Field::try_inverse(&self)
    }
}

impl ShortFieldElement for QM31 {
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn one() -> Self {
        Self::ONE
    }
}

impl ShortExtensionField<Mersenne31> for QM31 {
    #[inline]
    fn from_base(value: Mersenne31) -> Self {
        Self::from(value)
    }

    fn fold_base_columns(
        entries: &[Mersenne31],
        column_stride: usize,
        rows: usize,
        weights: &[Self],
    ) -> Option<Vec<Self>> {
        type Packing = <Mersenne31 as P3Field>::Packing;
        const LANES: usize = Packing::WIDTH;
        const TILE_ROWS: usize = 256;
        const { assert!(TILE_ROWS % LANES == 0) };

        if LANES == 1 || rows < LANES || rows % LANES != 0 {
            return None;
        }

        let packed_weights: Vec<_> = weights.iter().copied().map(PackedQM31::from).collect();
        let mut result = Vec::with_capacity(rows);
        let output = &mut result.spare_capacity_mut()[..rows];
        #[cfg(feature = "parallel")]
        let tiles = output.par_chunks_mut(TILE_ROWS);
        #[cfg(not(feature = "parallel"))]
        let tiles = output.chunks_mut(TILE_ROWS);
        tiles.enumerate().for_each(|(tile_index, tile)| {
            // Keep the output tile in cache while streaming the matching slice of each column.
            let start = tile_index * TILE_ROWS;
            let end = start + tile.len();
            let mut sums = [PackedQM31::ZERO; TILE_ROWS / LANES];
            let sums = &mut sums[..tile.len() / LANES];

            for (column, &weight) in entries.chunks_exact(column_stride).zip(&packed_weights) {
                let values = Packing::pack_slice(&column[start..end]);
                for (sum, &value) in sums.iter_mut().zip(values) {
                    *sum += weight * value;
                }
            }

            let values = <PackedQM31 as PackedFieldExtension<Mersenne31, QM31>>::to_ext_iter(
                sums.iter().copied(),
            );
            for (slot, value) in tile.iter_mut().zip(values) {
                slot.write(value);
            }
        });
        // SAFETY: all tiles have a whole number of lanes and write each output slot once.
        unsafe { result.set_len(rows) };
        Some(result)
    }

    #[inline]
    fn from_basis_coefficients_fn<F>(coefficient: F) -> Self
    where
        F: FnMut(usize) -> Mersenne31,
    {
        BasedVectorSpace::<Mersenne31>::from_basis_coefficients_fn(coefficient)
    }

    #[inline]
    fn basis_coefficients(&self) -> &[Mersenne31] {
        BasedVectorSpace::<Mersenne31>::as_basis_coefficients_slice(self)
    }

    #[inline]
    fn mul_base(self, scalar: Mersenne31) -> Self {
        self * scalar
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        P3Field::try_inverse(&self)
    }
}

impl ShortFieldElement for Goldilocks {
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn one() -> Self {
        Self::ONE
    }
}

impl ShortBaseField for Goldilocks {
    const NAME: &'static str = "Goldilocks";
    const MODULUS: u128 = 0xffff_ffff_0000_0001;
    const CANONICAL_BYTES: usize = 8;
    const EXTENSION_DEGREE: usize = 2;
    const DECIDE_SETUP_MODE: ShortQaDecideSetupMode = ShortQaDecideSetupMode::DirectInterleavedV1;
    const NONZERO_QA_SAMPLING: bool = true;
    type Extension = GoldilocksExt2;

    #[inline]
    fn from_u64(value: u64) -> Self {
        Self::new(value)
    }

    #[inline]
    fn to_canonical_u64(self) -> u64 {
        PrimeField64::as_canonical_u64(&self)
    }

    #[inline]
    fn from_canonical_u64_checked(value: u64) -> Option<Self> {
        ((value as u128) < Self::MODULUS).then(|| Self::new(value))
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        P3Field::try_inverse(&self)
    }
}

impl ShortFieldElement for GoldilocksExt2 {
    #[inline]
    fn zero() -> Self {
        Self::ZERO
    }

    #[inline]
    fn one() -> Self {
        Self::ONE
    }
}

impl ShortExtensionField<Goldilocks> for GoldilocksExt2 {
    #[inline]
    fn from_base(value: Goldilocks) -> Self {
        Self::from(value)
    }

    #[inline]
    fn from_basis_coefficients_fn<F>(coefficient: F) -> Self
    where
        F: FnMut(usize) -> Goldilocks,
    {
        BasedVectorSpace::<Goldilocks>::from_basis_coefficients_fn(coefficient)
    }

    #[inline]
    fn basis_coefficients(&self) -> &[Goldilocks] {
        BasedVectorSpace::<Goldilocks>::as_basis_coefficients_slice(self)
    }

    #[inline]
    fn mul_base(self, scalar: Goldilocks) -> Self {
        self * scalar
    }

    #[inline]
    fn try_inverse(self) -> Option<Self> {
        P3Field::try_inverse(&self)
    }
}

/// A QA generator stored over the small base field and lifted on demand.
#[derive(Clone, Debug)]
pub struct ShortQaCode<B: ShortBaseField> {
    message_len: usize,
    index: usize,
    alphas: Vec<Vec<B>>,
    generator_digest: [u8; 32],
    nonzero_frequency_sampling: bool,
    systematic_first_block: bool,
}

/// An MLE claim on a matrix over a short field extension.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaMatrixClaim<E> {
    /// Claimed MLE value.
    pub value: E,
    /// Row and column MLE points.
    pub point: (Vec<E>, Vec<E>),
}

/// Deterministic reduction of a QA generator claim to its fixed alpha matrix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShortQaGeneratorReduction<E> {
    /// Whether the prover-side value matches the materialized QA generator.
    pub ok: bool,
    /// Product of both WHT normalizations and the tensor-point merge.
    pub normalization: E,
    /// Remaining MLE claim on the fixed alpha matrix `H_j`.
    pub alpha_claim: ShortQaMatrixClaim<E>,
}

impl<B: ShortBaseField> ShortQaCode<B> {
    /// Samples a deterministic systematic QA generator.
    pub fn sample_systematic(
        message_len: usize,
        index: usize,
        seed: [u8; 32],
    ) -> Result<Self, Error> {
        if message_len == 0
            || !message_len.is_power_of_two()
            || index <= 1
            || !index.is_power_of_two()
        {
            return Err(Error::EncodingError);
        }
        if B::NONZERO_QA_SAMPLING {
            let inverse_len = B::from_u64(message_len as u64)
                .try_inverse()
                .ok_or(Error::EncodingError)?;
            // Normalizing a tuple of independent invertible generators by its
            // first generator preserves the code and makes the first block systematic.
            let mut alphas = Vec::with_capacity(index);
            alphas.push(vec![inverse_len; message_len]);
            for block in 1..index {
                alphas.push(
                    (0..message_len)
                        .map(|row| {
                            sample_generator_element::<B>(
                                &seed,
                                message_len,
                                index,
                                block,
                                row,
                                true,
                            )
                            .map(|value| value * inverse_len)
                        })
                        .collect::<Result<Vec<_>, Error>>()?,
                );
            }
            let generator_digest = qa_generator_digest::<B>(&alphas)?;
            return Ok(Self {
                message_len,
                index,
                alphas,
                generator_digest,
                nonzero_frequency_sampling: true,
                systematic_first_block: true,
            });
        }
        let mut coefficient_columns = Vec::with_capacity(index);
        let mut identity = vec![B::zero(); message_len];
        identity[0] = B::one();
        coefficient_columns.push(identity);
        for block in 1..index {
            coefficient_columns.push(
                (0..message_len)
                    .map(|row| {
                        sample_generator_element::<B>(&seed, message_len, index, block, row, false)
                    })
                    .collect::<Result<Vec<_>, Error>>()?,
            );
        }
        Self::from_group_algebra(coefficient_columns)
    }

    /// Builds a code from group-algebra coefficient columns.
    pub fn from_group_algebra(mut coefficient_columns: Vec<Vec<B>>) -> Result<Self, Error> {
        if coefficient_columns.len() <= 1 || !coefficient_columns.len().is_power_of_two() {
            return Err(Error::EncodingError);
        }
        let message_len = coefficient_columns[0].len();
        if message_len == 0
            || !message_len.is_power_of_two()
            || coefficient_columns
                .iter()
                .any(|column| column.len() != message_len)
        {
            return Err(Error::EncodingError);
        }
        let inverse_len = B::from_u64(message_len as u64)
            .try_inverse()
            .ok_or(Error::EncodingError)?;
        for alpha in &mut coefficient_columns {
            short_wht_in_place(alpha)?;
            alpha.iter_mut().for_each(|value| *value *= inverse_len);
        }
        let systematic_first_block = coefficient_columns[0].iter().all(|alpha| *alpha == inverse_len);
        let generator_digest = qa_generator_digest::<B>(&coefficient_columns)?;
        Ok(Self {
            message_len,
            index: coefficient_columns.len(),
            alphas: coefficient_columns,
            generator_digest,
            nonzero_frequency_sampling: false,
            systematic_first_block,
        })
    }

    /// Returns the message length.
    pub fn message_len(&self) -> usize {
        self.message_len
    }

    /// Returns the code index and inverse rate.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the codeword length.
    pub fn codeword_len(&self) -> Result<usize, Error> {
        self.message_len
            .checked_mul(self.index)
            .ok_or(Error::EncodingError)
    }

    /// Returns the fixed alpha columns defining the QA generator.
    pub fn alphas(&self) -> &[Vec<B>] {
        &self.alphas
    }

    /// Returns the cached digest binding every generator coefficient.
    pub fn generator_digest(&self) -> [u8; 32] {
        self.generator_digest
    }

    /// Computes the finite-length QA distance over the small base field.
    pub fn distance_bound(&self, security_bits: usize) -> Result<QaDistanceBound, Error> {
        if B::NONZERO_QA_SAMPLING {
            if !self.nonzero_frequency_sampling {
                return Err(Error::InvalidParameters(
                    "B.8 requires parameters from nonzero-frequency sampling".into(),
                ));
            }
            return qa_nonzero_distance_bound(
                self.message_len,
                self.index,
                security_bits,
                u64::try_from(B::MODULUS).map_err(|_| Error::EncodingError)?,
            );
        }
        qa_distance_bound_with_modulus_log2(
            self.message_len,
            self.index,
            security_bits,
            (B::MODULUS as f64).log2(),
        )
    }

    /// Computes the entropy-only QA relative-distance threshold over the base field.
    pub fn entropy_distance_bound(&self) -> Result<QaDistanceBound, Error> {
        qa_entropy_distance_bound_with_modulus_log2(
            self.message_len,
            self.index,
            (B::MODULUS as f64).log2(),
        )
    }

    /// Returns the internal target for code generation and row sampling.
    pub fn query_security_bits(&self, security_bits: usize) -> Result<usize, Error> {
        if B::NONZERO_QA_SAMPLING {
            security_bits
                .checked_add(NONZERO_QA_SECURITY_SLACK_BITS)
                .ok_or(Error::EncodingError)
        } else {
            Ok(security_bits)
        }
    }

    /// Selects the actual QA distance used by proximity checks.
    pub fn proximity_distance_bound(&self, security_bits: usize) -> Result<QaDistanceBound, Error> {
        if B::NONZERO_QA_SAMPLING || B::FINITE_LENGTH_PROXIMITY {
            self.distance_bound(self.query_security_bits(security_bits)?)
        } else {
            self.entropy_distance_bound()
        }
    }

    /// Computes the QA distance after random-foldable extension layers.
    pub fn distance_after_rf(
        &self,
        security_bits: usize,
        rf_layers: usize,
    ) -> Result<QaRfDistanceBound, Error> {
        let qa = self.proximity_distance_bound(security_bits)?;
        let relative_distance = rf_extended_relative_distance(
            qa.relative_distance,
            self.codeword_len()?,
            rf_layers,
            (B::MODULUS as f64).log2(),
            self.query_security_bits(security_bits)?,
        )?;
        Ok(QaRfDistanceBound {
            qa,
            relative_distance,
            rf_layers,
        })
    }

    /// Computes the RF-adjusted query count for this short-field QA code.
    pub fn num_queries(
        &self,
        security_bits: usize,
        rf_layers: usize,
        available_rows: usize,
    ) -> Result<usize, Error> {
        if available_rows == 0 {
            return Err(Error::EncodingError);
        }
        let bound = match self.distance_after_rf(security_bits, rf_layers) {
            Ok(bound) => bound,
            Err(Error::InvalidParameters(_)) => return Ok(available_rows),
            Err(error) => return Err(error),
        };
        Ok(queries_for_relative_distance(
            self.query_security_bits(security_bits)?,
            bound.relative_distance,
        )?
        .min(available_rows))
    }

    /// Encodes one base-field message into a preallocated codeword.
    pub fn encode_base_into(&self, message: &[B], output: &mut [B]) -> Result<(), Error> {
        if message.len() != self.message_len || output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        output[..self.message_len].copy_from_slice(message);
        self.encode_base_in_place(output)
    }

    /// Encodes a base-field message stored in the first codeword block.
    pub fn encode_base_in_place(&self, output: &mut [B]) -> Result<(), Error> {
        if output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        let (first_block, remaining_blocks) = output.split_at_mut(self.message_len);
        if self.has_systematic_first_block() {
            // H diag(1 / k) H is identity. Use parity storage for the shared
            // transform so the first block can retain the original message.
            let (spectrum, other_parity) = remaining_blocks.split_at_mut(self.message_len);
            spectrum.copy_from_slice(first_block);
            short_wht_blocked_in_place(spectrum)?;
            if !other_parity.is_empty() {
                encode_remaining_base_blocks(spectrum, other_parity, &self.alphas[2..])?;
            }
            apply_base_spectrum_in_place(spectrum, &self.alphas[1])
        } else {
            short_wht_blocked_in_place(first_block)?;
            encode_remaining_base_blocks(first_block, remaining_blocks, &self.alphas[1..])?;
            apply_base_spectrum_in_place(first_block, &self.alphas[0])
        }
    }

    /// Encodes one extension-field message with the lifted QA generator.
    pub fn encode_extension(&self, message: &[B::Extension]) -> Result<Vec<B::Extension>, Error> {
        let mut output = vec![B::Extension::zero(); self.codeword_len()?];
        self.encode_extension_into(message, &mut output)?;
        Ok(output)
    }

    /// Encodes one extension-field message into a preallocated codeword.
    pub fn encode_extension_into(
        &self,
        message: &[B::Extension],
        output: &mut [B::Extension],
    ) -> Result<(), Error> {
        if self.has_systematic_first_block() && self.index() == 2 {
            if message.len() != self.message_len || output.len() != self.codeword_len()? {
                return Err(Error::EncodingError);
            }
            // H diag(1/K) H = I, also after scalar extension. Keep the
            // systematic half and transform only the parity half.
            let (first, parity) = output.split_at_mut(self.message_len);
            first.copy_from_slice(message);
            parity.copy_from_slice(message);
            projection_wht_in_place(parity)?;
            projection_scale_in_place::<B>(parity, &self.alphas[1]);
            return projection_wht_in_place(parity);
        }
        self.encode_extension_into_with_wht(
            message,
            output,
            short_wht_blocked_in_place::<B::Extension>,
        )
    }

    fn encode_extension_into_with_wht(
        &self,
        message: &[B::Extension],
        output: &mut [B::Extension],
        wht: fn(&mut [B::Extension]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if message.len() != self.message_len || output.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        output[..self.message_len].copy_from_slice(message);
        let (spectrum, remaining_blocks) = output.split_at_mut(self.message_len);
        wht(spectrum)?;
        encode_remaining_extension_blocks::<B>(spectrum, remaining_blocks, &self.alphas[1..], wht)?;
        spectrum
            .iter_mut()
            .zip(&self.alphas[0])
            .for_each(|(value, alpha)| *value = value.mul_base(*alpha));
        wht(spectrum)
    }

    /// Applies the lifted QA generator to an extension-field right vector.
    pub fn generator_right_projection_extension(
        &self,
        right: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if std::env::var("QA_GENERATOR_PROJECTION_OPT").as_deref() != Ok("0") {
            return self.generator_right_projection_optimized(right);
        }
        self.generator_right_projection_legacy(right)
    }

    fn generator_right_projection_legacy(
        &self,
        right: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        // A standalone projection has no outer column parallelism.
        let mut output = vec![B::Extension::zero(); self.codeword_len()?];
        self.encode_extension_into_with_wht(
            right,
            &mut output,
            short_wht_in_place::<B::Extension>,
        )?;
        Ok(output)
    }

    /// Projects an extension-field left vector through the lifted QA generator.
    pub fn generator_left_projection_extension(
        &self,
        left: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if std::env::var("QA_GENERATOR_PROJECTION_OPT").as_deref() != Ok("0") {
            return self.generator_left_projection_optimized(left);
        }
        self.generator_left_projection_legacy(left)
    }

    /// Apply a sampled left vector without materializing both halves of a
    /// systematic rate-1/2 codeword. The left block contributes its weights
    /// directly. Only the parity block needs a pair of transforms.
    pub(crate) fn project_selected_rows(
        &self,
        selected: impl Iterator<Item = (usize, B::Extension)>,
    ) -> Result<Vec<B::Extension>, Error> {
        let n = self.message_len;
        let length = self.codeword_len()?;
        if self.has_systematic_first_block() && self.index() == 2
            && n >= PROJECTION_PARALLEL_MIN
            && selected.size_hint().1.is_some_and(|m| m <= n / 8)
            && std::env::var("QA_GENERATOR_PROJECTION_OPT").as_deref() != Ok("0")
        {
            #[cfg(feature = "parallel")]
            let mut parity: Vec<_> = (0..n).into_par_iter().map(|_| B::Extension::zero()).collect();
            #[cfg(not(feature = "parallel"))]
            let mut parity = vec![B::Extension::zero(); n];
            let mut systematic = Vec::new();
            for (index, weight) in selected {
                if index >= length {
                    return Err(Error::InvalidNumberOfVariables);
                }
                if index < n {
                    systematic.push((index, weight));
                } else {
                    parity[index - n] += weight;
                }
            }
            projection_wht_in_place(&mut parity)?;
            projection_scale_in_place::<B>(&mut parity, &self.alphas[1]);
            projection_wht_in_place(&mut parity)?;
            for (index, weight) in systematic {
                parity[index] += weight;
            }
            return Ok(parity);
        }
        let mut dense = vec![B::Extension::zero(); length];
        for (index, weight) in selected {
            *dense.get_mut(index).ok_or(Error::InvalidNumberOfVariables)? += weight;
        }
        self.generator_left_projection_extension(&dense)
    }

    fn generator_left_projection_legacy(
        &self,
        left: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if left.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        let mut projected = vec![B::Extension::zero(); self.message_len];
        for (block, alpha) in left.chunks_exact(self.message_len).zip(&self.alphas) {
            let mut values = block.to_vec();
            short_wht_in_place(&mut values)?;
            values
                .iter_mut()
                .zip(alpha)
                .for_each(|(value, coefficient)| *value = value.mul_base(*coefficient));
            short_wht_in_place(&mut values)?;
            projected
                .iter_mut()
                .zip(values)
                .for_each(|(target, value)| *target += value);
        }
        Ok(projected)
    }

    pub(crate) fn has_systematic_first_block(&self) -> bool {
        self.systematic_first_block
    }

    fn generator_right_projection_optimized(
        &self,
        right: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if right.len() != self.message_len {
            return Err(Error::EncodingError);
        }
        let output_len = self.codeword_len()?;
        let mut output = projection_repeat_copy(right, output_len);
        // H diag(1/K) H = I. Keep this block directly, and use the first
        // parity block as the shared H*right scratch for all other blocks.
        let first = usize::from(self.has_systematic_first_block());
        let (_, transformed) = output.split_at_mut(first * self.message_len);
        let (spectrum, remaining) = transformed.split_at_mut(self.message_len);
        projection_wht_in_place(spectrum)?;
        #[cfg(feature = "parallel")]
        remaining.par_chunks_mut(self.message_len)
            .zip(self.alphas[first + 1..].par_iter())
            .try_for_each(|(block, alpha)| {
                projection_product_into::<B>(block, spectrum, alpha);
                projection_wht_in_place(block)
            })?;
        #[cfg(not(feature = "parallel"))]
        for (block, alpha) in remaining.chunks_mut(self.message_len).zip(&self.alphas[first + 1..]) {
            projection_product_into::<B>(block, spectrum, alpha);
            projection_wht_in_place(block)?;
        }
        projection_scale_in_place::<B>(spectrum, &self.alphas[first]);
        projection_wht_in_place(spectrum)?;
        Ok(output)
    }

    fn generator_left_projection_optimized(
        &self,
        left: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if left.len() != self.codeword_len()? {
            return Err(Error::EncodingError);
        }
        let mut projected = projection_repeat_copy(&left[..self.message_len], self.message_len);
        if !self.has_systematic_first_block() {
            projection_wht_in_place(&mut projected)?;
            projection_scale_in_place::<B>(&mut projected, &self.alphas[0]);
            projection_wht_in_place(&mut projected)?;
        }
        for (block, alpha) in left[self.message_len..].chunks_exact(self.message_len).zip(&self.alphas[1..]) {
            let mut values = projection_repeat_copy(block, self.message_len);
            projection_wht_in_place(&mut values)?;
            projection_scale_in_place::<B>(&mut values, alpha);
            projection_wht_in_place(&mut values)?;
            #[cfg(feature = "parallel")]
            if self.message_len >= PROJECTION_PARALLEL_MIN {
                projected.par_iter_mut().zip(values.into_par_iter())
                    .for_each(|(target, value)| *target += value);
                continue;
            }
            projected.iter_mut().zip(values).for_each(|(target, value)| *target += value);
        }
        Ok(projected)
    }

    /// Evaluates the lifted QA generator's multilinear extension directly.
    pub fn evaluate_generator_mle_extension(
        &self,
        left_point: &[B::Extension],
        right_point: &[B::Extension],
    ) -> Result<B::Extension, Error> {
        if left_point.len() != self.codeword_len()?.ilog2() as usize
            || right_point.len() != self.message_len.ilog2() as usize
        {
            return Err(Error::InvalidNumberOfVariables);
        }
        let left = short_tensor_weights(left_point);
        let right = short_tensor_weights(right_point);
        let projected = self.generator_right_projection_extension(&right)?;
        Ok(left
            .into_iter()
            .zip(projected)
            .map(|(left_value, projected_value)| left_value * projected_value)
            .fold(B::Extension::zero(), |sum, value| sum + value))
    }

    /// Reduces a prover-side generator claim to an MLE claim on `H_j`.
    pub fn reduce_prover(
        &self,
        claim: &ShortQaMatrixClaim<B::Extension>,
    ) -> Result<ShortQaGeneratorReduction<B::Extension>, Error> {
        let expected = self.evaluate_generator_mle_extension(&claim.point.0, &claim.point.1)?;
        let mut reduction = reduce_short_generator_claim::<B>(self.message_len, self.index, claim)?;
        reduction.ok = expected == claim.value;
        Ok(reduction)
    }

    /// Reconstructs the alpha-matrix claim without reading generator coefficients.
    pub fn verify_as_subprotocol(
        message_len: usize,
        index: usize,
        claim: &ShortQaMatrixClaim<B::Extension>,
    ) -> Result<ShortQaGeneratorReduction<B::Extension>, Error> {
        reduce_short_generator_claim::<B>(message_len, index, claim)
    }
}

/// A random-foldable source code derived from a short-field QA code.
#[derive(Clone, Debug)]
pub struct ShortQaRandomFoldableCode<B: ShortBaseField> {
    target_level: usize,
    switch_ratio: usize,
    diagonals: Vec<Vec<B>>,
}

impl<B: ShortBaseField> ShortQaRandomFoldableCode<B> {
    /// Samples `RF^log2(switch_ratio)(G_target)` over the base field.
    pub fn sample<R: RngCore>(
        target_level: usize,
        target: &ShortQaCode<B>,
        switch_ratio: usize,
        rng: &mut R,
    ) -> Result<Self, Error> {
        let layers = rf_layers_for_switch(switch_ratio, false)?;
        let mut child_len = target.codeword_len()?;
        let mut diagonals = Vec::with_capacity(layers);
        for _ in 0..layers {
            let mut diagonal = Vec::with_capacity(child_len);
            for _ in 0..child_len {
                diagonal.push(sample_nonzero_base::<B, _>(rng));
            }
            diagonals.push(diagonal);
            child_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
        }
        Ok(Self {
            target_level,
            switch_ratio,
            diagonals,
        })
    }

    /// Returns the level of the QA generator underlying this derived code.
    pub fn target_level(&self) -> usize {
        self.target_level
    }

    /// Returns the source message length.
    pub fn message_len(&self, target: &ShortQaCode<B>) -> Result<usize, Error> {
        target
            .message_len()
            .checked_mul(self.switch_ratio)
            .ok_or(Error::EncodingError)
    }

    /// Returns the derived codeword length.
    pub fn codeword_len(&self, target: &ShortQaCode<B>) -> Result<usize, Error> {
        target
            .codeword_len()?
            .checked_mul(self.switch_ratio)
            .ok_or(Error::EncodingError)
    }

    /// Returns the number of random-foldable layers.
    pub fn layers(&self) -> usize {
        self.diagonals.len()
    }

    /// Returns one RF diagonal by its one-based layer index.
    pub fn diagonal(&self, one_based_layer: usize) -> Result<&[B], Error> {
        self.diagonals
            .get(one_based_layer.checked_sub(1).ok_or(Error::EncodingError)?)
            .map(Vec::as_slice)
            .ok_or(Error::EncodingError)
    }

    /// Encodes one base-field source message with the derived code.
    pub fn encode_base(&self, target: &ShortQaCode<B>, message: &[B]) -> Result<Vec<B>, Error> {
        let mut output = vec![B::zero(); self.codeword_len(target)?];
        self.encode_base_into(target, message, &mut output)?;
        Ok(output)
    }

    /// Encodes a base-field source message into a caller-provided buffer.
    pub fn encode_base_into(
        &self,
        target: &ShortQaCode<B>,
        message: &[B],
        output: &mut [B],
    ) -> Result<(), Error> {
        if message.len() != self.message_len(target)?
            || output.len() != self.codeword_len(target)?
        {
            return Err(Error::EncodingError);
        }
        self.encode_base_implicit_zero_into(target, message, output)
    }

    /// Encodes a base-field prefix while treating its missing suffix as zero.
    pub fn encode_base_implicit_zero_into(
        &self,
        target: &ShortQaCode<B>,
        message_prefix: &[B],
        output: &mut [B],
    ) -> Result<(), Error> {
        let message_len = self.message_len(target)?;
        let target_message_len = target.message_len();
        let target_codeword_len = target.codeword_len()?;
        if message_prefix.len() > message_len || output.len() != self.codeword_len(target)? {
            return Err(Error::EncodingError);
        }
        output.fill(B::zero());
        #[cfg(feature = "parallel")]
        output
            .par_chunks_mut(target_codeword_len)
            .enumerate()
            .try_for_each(|(block, encoded_block)| {
                let start = block
                    .checked_mul(target_message_len)
                    .ok_or(Error::EncodingError)?;
                if start < message_prefix.len() {
                    let end = start
                        .checked_add(target_message_len)
                        .ok_or(Error::EncodingError)?
                        .min(message_prefix.len());
                    encoded_block[..end - start].copy_from_slice(&message_prefix[start..end]);
                    target.encode_base_in_place(encoded_block)?;
                }
                Ok(())
            })?;
        #[cfg(not(feature = "parallel"))]
        output
            .chunks_mut(target_codeword_len)
            .enumerate()
            .try_for_each(|(block, encoded_block)| {
                let start = block
                    .checked_mul(target_message_len)
                    .ok_or(Error::EncodingError)?;
                if start < message_prefix.len() {
                    let end = start
                        .checked_add(target_message_len)
                        .ok_or(Error::EncodingError)?
                        .min(message_prefix.len());
                    encoded_block[..end - start].copy_from_slice(&message_prefix[start..end]);
                    target.encode_base_in_place(encoded_block)?;
                }
                Ok(())
            })?;
        apply_base_rf_layers(output, target_codeword_len, &self.diagonals)
    }

    /// Encodes one extension-field source message by scalar extension.
    pub fn encode_extension(
        &self,
        target: &ShortQaCode<B>,
        message: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        let mut output = vec![B::Extension::zero(); self.codeword_len(target)?];
        self.encode_extension_into(target, message, &mut output)?;
        Ok(output)
    }

    /// Encodes an extension-field source message into a caller-provided buffer.
    pub fn encode_extension_into(
        &self,
        target: &ShortQaCode<B>,
        message: &[B::Extension],
        output: &mut [B::Extension],
    ) -> Result<(), Error> {
        self.encode_with_layers_into(target, message, self.layers(), output)
    }

    /// Applies the complete derived generator to a right vector.
    pub fn right_projection_extension(
        &self,
        target: &ShortQaCode<B>,
        right: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        self.encode_extension(target, right)
    }

    /// Applies the generator obtained after a prefix of the RF layers.
    pub fn right_projection_extension_with_layers(
        &self,
        target: &ShortQaCode<B>,
        right: &[B::Extension],
        layers: usize,
    ) -> Result<Vec<B::Extension>, Error> {
        if layers > self.layers() {
            return Err(Error::EncodingError);
        }
        let scale = 1usize
            .checked_shl(layers as u32)
            .ok_or(Error::EncodingError)?;
        let output_len = target
            .codeword_len()?
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        let mut output = vec![B::Extension::zero(); output_len];
        self.encode_with_layers_into(target, right, layers, &mut output)?;
        Ok(output)
    }

    fn encode_with_layers_into(
        &self,
        target: &ShortQaCode<B>,
        message: &[B::Extension],
        layers: usize,
        output: &mut [B::Extension],
    ) -> Result<(), Error> {
        if layers > self.layers() {
            return Err(Error::EncodingError);
        }
        let target_message_len = target.message_len();
        let target_codeword_len = target.codeword_len()?;
        let scale = 1usize
            .checked_shl(layers as u32)
            .ok_or(Error::EncodingError)?;
        let expected_message_len = target_message_len
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        let expected_output_len = target_codeword_len
            .checked_mul(scale)
            .ok_or(Error::EncodingError)?;
        if message.len() != expected_message_len || output.len() != expected_output_len {
            return Err(Error::EncodingError);
        }
        output.fill(B::Extension::zero());
        #[cfg(feature = "parallel")]
        output
            .par_chunks_mut(target_codeword_len)
            .zip(message.par_chunks(target_message_len))
            .try_for_each(|(encoded_block, message_block)| {
                target.encode_extension_into(message_block, encoded_block)
            })?;
        #[cfg(not(feature = "parallel"))]
        output
            .chunks_mut(target_codeword_len)
            .zip(message.chunks(target_message_len))
            .try_for_each(|(encoded_block, message_block)| {
                target.encode_extension_into(message_block, encoded_block)
            })?;

        let mut child_len = target_codeword_len;
        for diagonal in self.diagonals.iter().take(layers) {
            if diagonal.len() != child_len {
                return Err(Error::EncodingError);
            }
            let group_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
            #[cfg(feature = "parallel")]
            output.par_chunks_mut(group_len).for_each(|group| {
                let (left, right) = group.split_at_mut(child_len);
                for index in 0..child_len {
                    let direct = left[index];
                    let twisted = right[index].mul_base(diagonal[index]);
                    left[index] = direct + twisted;
                    right[index] = direct - twisted;
                }
            });
            #[cfg(not(feature = "parallel"))]
            output.chunks_mut(group_len).for_each(|group| {
                let (left, right) = group.split_at_mut(child_len);
                for index in 0..child_len {
                    let direct = left[index];
                    let twisted = right[index].mul_base(diagonal[index]);
                    left[index] = direct + twisted;
                    right[index] = direct - twisted;
                }
            });
            child_len = group_len;
        }
        Ok(())
    }

    /// Projects a left vector through the complete derived generator.
    pub fn left_projection_extension(
        &self,
        target: &ShortQaCode<B>,
        left: &[B::Extension],
    ) -> Result<Vec<B::Extension>, Error> {
        if left.len() != self.codeword_len(target)? {
            return Err(Error::EncodingError);
        }
        short_qa_rfc_left_projection_recursive::<B>(target, left, &self.diagonals, self.layers())
    }
}

fn sample_unbiased_base<B: ShortBaseField, R: RngCore>(rng: &mut R) -> B {
    B::sample_uniform(rng)
}

fn sample_nonzero_base<B: ShortBaseField, R: RngCore>(rng: &mut R) -> B {
    loop {
        let value = sample_unbiased_base::<B, _>(rng);
        if value != B::zero() {
            return value;
        }
    }
}

fn apply_base_rf_layers<B: ShortBaseField>(
    output: &mut [B],
    target_codeword_len: usize,
    diagonals: &[Vec<B>],
) -> Result<(), Error> {
    let mut child_len = target_codeword_len;
    for diagonal in diagonals {
        if diagonal.len() != child_len {
            return Err(Error::EncodingError);
        }
        let group_len = child_len.checked_mul(2).ok_or(Error::EncodingError)?;
        #[cfg(feature = "parallel")]
        output.par_chunks_mut(group_len).for_each(|group| {
            let (left, right) = group.split_at_mut(child_len);
            for index in 0..child_len {
                let direct = left[index];
                let twisted = diagonal[index] * right[index];
                left[index] = direct + twisted;
                right[index] = direct - twisted;
            }
        });
        #[cfg(not(feature = "parallel"))]
        output.chunks_mut(group_len).for_each(|group| {
            let (left, right) = group.split_at_mut(child_len);
            for index in 0..child_len {
                let direct = left[index];
                let twisted = diagonal[index] * right[index];
                left[index] = direct + twisted;
                right[index] = direct - twisted;
            }
        });
        child_len = group_len;
    }
    Ok(())
}

fn short_qa_rfc_left_projection_recursive<B: ShortBaseField>(
    target: &ShortQaCode<B>,
    left: &[B::Extension],
    diagonals: &[Vec<B>],
    layer: usize,
) -> Result<Vec<B::Extension>, Error> {
    if layer == 0 {
        return target.generator_left_projection_extension(left);
    }
    if left.len() % 2 != 0 {
        return Err(Error::EncodingError);
    }
    let half = left.len() / 2;
    let (top, bottom) = left.split_at(half);
    let diagonal = diagonals.get(layer - 1).ok_or(Error::EncodingError)?;
    if diagonal.len() != half {
        return Err(Error::EncodingError);
    }
    let direct = top
        .iter()
        .zip(bottom)
        .map(|(top, bottom)| *top + *bottom)
        .collect::<Vec<_>>();
    let twisted = top
        .iter()
        .zip(bottom)
        .zip(diagonal)
        .map(|((top, bottom), diagonal)| (*top - *bottom).mul_base(*diagonal))
        .collect::<Vec<_>>();
    let mut projected =
        short_qa_rfc_left_projection_recursive::<B>(target, &direct, diagonals, layer - 1)?;
    projected.extend(short_qa_rfc_left_projection_recursive::<B>(
        target,
        &twisted,
        diagonals,
        layer - 1,
    )?);
    Ok(projected)
}

fn reduce_short_generator_claim<B: ShortBaseField>(
    message_len: usize,
    index: usize,
    claim: &ShortQaMatrixClaim<B::Extension>,
) -> Result<ShortQaGeneratorReduction<B::Extension>, Error> {
    if message_len == 0
        || !message_len.is_power_of_two()
        || index <= 1
        || !index.is_power_of_two()
        || claim.point.0.len() != message_len.ilog2() as usize + index.ilog2() as usize
        || claim.point.1.len() != message_len.ilog2() as usize
    {
        return Err(Error::InvalidNumberOfVariables);
    }
    let block_variables = index.ilog2() as usize;
    let (block_point, left_message_point) = claim.point.0.split_at(block_variables);
    let (left_normalization, transformed_left) =
        transform_short_wht_tensor_point::<B>(left_message_point)?;
    let (right_normalization, transformed_right) =
        transform_short_wht_tensor_point::<B>(&claim.point.1)?;
    let merged_point = merge_short_tensor_points(&transformed_left, &transformed_right)?;
    let normalization = left_normalization * right_normalization;
    let inverse_normalization = normalization
        .try_inverse()
        .ok_or(Error::InvalidCommitment)?;
    Ok(ShortQaGeneratorReduction {
        ok: true,
        normalization,
        alpha_claim: ShortQaMatrixClaim {
            value: claim.value * inverse_normalization,
            point: (merged_point, block_point.to_vec()),
        },
    })
}

fn transform_short_wht_tensor_point<B: ShortBaseField>(
    point: &[B::Extension],
) -> Result<(B::Extension, Vec<B::Extension>), Error> {
    let one = B::Extension::one();
    let mut normalization = one;
    let mut transformed = Vec::with_capacity(point.len());
    for value in point {
        let denominator = one + *value;
        let inverse = denominator.try_inverse().ok_or(Error::InvalidCommitment)?;
        normalization *= denominator;
        transformed.push((one - *value) * inverse);
    }
    Ok((normalization, transformed))
}

fn merge_short_tensor_points<E: ShortFieldElement>(
    left: &[E],
    right: &[E],
) -> Result<Vec<E>, Error> {
    if left.len() != right.len() {
        return Err(Error::InvalidNumberOfVariables);
    }
    Ok(left
        .iter()
        .zip(right)
        .map(|(left_value, right_value)| *left_value * *right_value)
        .collect())
}

/// A geometric short-prime QA sequence down to the direct base level.
#[derive(Clone, Debug)]
pub struct ShortQaFold<B: ShortBaseField> {
    witness_size: usize,
    extension_columns: usize,
    switch_ratio: usize,
    rf_layers: usize,
    recursive_index: usize,
    codes: Vec<ShortQaCode<B>>,
    generator_digest: [u8; 32],
}

impl<B: ShortBaseField> ShortQaFold<B> {
    /// Builds a code sequence for a base-field witness.
    ///
    /// Every level uses inverse rate two. Explicit inverse rate four remains
    /// available through `new_with_recursive_index` for historical comparisons.
    pub fn new(
        witness_size: usize,
        extension_columns: usize,
        top_index: usize,
        seed: [u8; 32],
    ) -> Result<Self, Error> {
        Self::new_with_recursive_index(
            witness_size, extension_columns, top_index, QAFOLD_RECURSIVE_INDEX, seed,
        )
    }

    /// Builds a sequence with inverse rate two or four below the field-selected top levels.
    pub fn new_with_recursive_index(
        witness_size: usize,
        extension_columns: usize,
        top_index: usize,
        recursive_index: usize,
        seed: [u8; 32],
    ) -> Result<Self, Error> {
        if witness_size == 0
            || !witness_size.is_power_of_two()
            || extension_columns <= 1
            || !extension_columns.is_power_of_two()
            || top_index != QAFOLD_TOP_INDEX
            || !matches!(recursive_index, 2 | 4)
        {
            return Err(Error::EncodingError);
        }
        let base_columns = extension_columns
            .checked_mul(B::EXTENSION_DEGREE)
            .ok_or(Error::EncodingError)?;
        if witness_size % base_columns != 0 {
            return Err(Error::EncodingError);
        }
        let mut message_len = witness_size / base_columns;
        let mut descending = Vec::new();
        loop {
            descending.push(message_len);
            if message_len < extension_columns {
                break;
            }
            if message_len % extension_columns != 0 {
                return Err(Error::EncodingError);
            }
            message_len /= extension_columns;
        }
        descending.reverse();
        let rf_layers = rf_layers_for_switch(extension_columns, false)?;
        let levels = descending.len();
        let codes = descending
            .into_iter()
            .enumerate()
            .map(|(level, length)| {
                ShortQaCode::sample_systematic(
                    length,
                    qafold_short_index_for_level_with_recursive_index::<B>(level, levels, recursive_index)?,
                    derive_level_seed(&seed, level),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let generator_digest = qa_sequence_generator_digest::<B>(&codes);
        Ok(Self {
            witness_size,
            extension_columns,
            switch_ratio: extension_columns,
            rf_layers,
            recursive_index,
            codes,
            generator_digest,
        })
    }

    /// Returns the base-field witness size.
    pub fn witness_size(&self) -> usize {
        self.witness_size
    }

    /// Returns the number of extension-field columns after packing.
    pub fn extension_columns(&self) -> usize {
        self.extension_columns
    }

    /// Returns the number of base-field columns at the top level.
    pub fn base_columns(&self) -> Result<usize, Error> {
        self.extension_columns
            .checked_mul(B::EXTENSION_DEGREE)
            .ok_or(Error::EncodingError)
    }

    /// Returns the geometric switch ratio.
    pub fn switch_ratio(&self) -> usize {
        self.switch_ratio
    }

    /// Returns the number of RF layers used at each geometric code switch.
    pub fn rf_layers(&self) -> usize {
        self.rf_layers
    }

    /// Returns the RF-depth used by the active proximity model.
    pub fn proximity_rf_layers(&self) -> usize {
        match B::DECIDE_SETUP_MODE {
            ShortQaDecideSetupMode::RfV1 => self.rf_layers,
            ShortQaDecideSetupMode::DirectInterleavedV1 => 0,
        }
    }

    /// Returns the selected inverse rate below the field-selected top levels.
    pub fn recursive_index(&self) -> usize {
        self.recursive_index
    }

    /// Returns all codes in ascending message-length order.
    pub fn codes(&self) -> &[ShortQaCode<B>] {
        &self.codes
    }

    /// Returns the cached digest binding all QA generators in this sequence.
    pub fn generator_digest(&self) -> [u8; 32] {
        self.generator_digest
    }

    /// Returns the top-level base-field QA code.
    pub fn top_code(&self) -> Result<&ShortQaCode<B>, Error> {
        self.codes.last().ok_or(Error::EncodingError)
    }

    /// Returns the query count for one recursive level under the active setup policy.
    pub fn num_queries(
        &self,
        level: usize,
        security_bits: usize,
        available_rows: usize,
    ) -> Result<usize, Error> {
        self.codes
            .get(level)
            .ok_or(Error::EncodingError)?
            .num_queries(security_bits, self.proximity_rf_layers(), available_rows)
    }

    /// Materializes and encodes one group of extension-degree base columns.
    ///
    /// This is the largest live base-field buffer in the streaming prover.
    pub fn encode_top_group(&self, group: usize, witness_seed: u64) -> Result<Vec<Vec<B>>, Error> {
        if group >= self.extension_columns {
            return Err(Error::EncodingError);
        }
        let code = self.top_code()?;
        let message_len = code.message_len();
        let codeword_len = code.codeword_len()?;
        #[cfg(feature = "parallel")]
        let encoded = (0..B::EXTENSION_DEGREE)
            .into_par_iter()
            .map(|coefficient| {
                let column = group * B::EXTENSION_DEGREE + coefficient;
                let mut codeword = vec![B::zero(); codeword_len];
                codeword[..message_len]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(row, value)| {
                        let position = column * message_len + row;
                        *value = B::from_u64(mix64(witness_seed ^ position as u64));
                    });
                code.encode_base_in_place(&mut codeword)?;
                Ok(codeword)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        #[cfg(not(feature = "parallel"))]
        let encoded = (0..B::EXTENSION_DEGREE)
            .map(|coefficient| {
                let column = group * B::EXTENSION_DEGREE + coefficient;
                let mut codeword = vec![B::zero(); codeword_len];
                for (row, value) in codeword[..message_len].iter_mut().enumerate() {
                    let position = column * message_len + row;
                    *value = B::from_u64(mix64(witness_seed ^ position as u64));
                }
                code.encode_base_in_place(&mut codeword)?;
                Ok(codeword)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(encoded)
    }

    /// Packs one encoded base-column group and accumulates its challenge product.
    pub fn accumulate_top_group(
        &self,
        encoded_columns: &[Vec<B>],
        challenges: &[B::Extension],
        accumulator: &mut [B::Extension],
    ) -> Result<(), Error> {
        let codeword_len = self.top_code()?.codeword_len()?;
        if encoded_columns.len() != B::EXTENSION_DEGREE
            || challenges.len() != B::EXTENSION_DEGREE
            || encoded_columns
                .iter()
                .any(|column| column.len() != codeword_len)
            || accumulator.len() != codeword_len
        {
            return Err(Error::EncodingError);
        }
        #[cfg(feature = "parallel")]
        accumulator
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, target)| {
                *target += encoded_columns
                    .iter()
                    .zip(challenges)
                    .map(|(column, challenge)| challenge.mul_base(column[row]))
                    .fold(B::Extension::zero(), |left, right| left + right);
            });
        #[cfg(not(feature = "parallel"))]
        accumulator
            .iter_mut()
            .enumerate()
            .for_each(|(row, target)| {
                *target += encoded_columns
                    .iter()
                    .zip(challenges)
                    .map(|(column, challenge)| challenge.mul_base(column[row]))
                    .fold(B::Extension::zero(), |left, right| left + right);
            });
        Ok(())
    }

    /// Derives one deterministic extension-field challenge for a packed column.
    pub fn packing_challenge(group: usize, seed: u64) -> B::Extension {
        B::Extension::from_basis_coefficients_fn(|coefficient| {
            B::from_u64(mix64(seed ^ ((group as u64) << 32) ^ coefficient as u64))
        })
    }
}

// Keep the original MSB-first order. Each worker forms complete contiguous
// rows of the outer product, reusing the low selector table from L1.
pub(crate) fn short_tensor_weights<F: ShortFieldElement>(point: &[F]) -> Vec<F> {
    #[cfg(feature = "parallel")]
    if point.len() >= 14 {
        let (high, low) = point.split_at(point.len() - 10);
        let high = short_tensor_weights(high);
        let low = short_tensor_weights(low);
        return (0..high.len() * low.len())
            .into_par_iter()
            .map(|i| high[i >> 10] * low[i & 1023])
            .collect();
    }

    let mut weights = vec![F::one()];
    for challenge in point {
        let mut next = Vec::with_capacity(weights.len() * 2);
        for weight in weights {
            next.push(weight);
            next.push(weight * *challenge);
        }
        weights = next;
    }
    weights
}

const PROJECTION_PARALLEL_MIN: usize = 1 << 14;

/// First-touches projection buffers in parallel without a preceding zero pass.
fn projection_repeat_copy<F: ShortFieldElement>(input: &[F], output_len: usize) -> Vec<F> {
    debug_assert!(!input.is_empty() && input.len().is_power_of_two());
    debug_assert_eq!(output_len % input.len(), 0);
    let mask = input.len() - 1;
    #[cfg(feature = "parallel")]
    if output_len >= PROJECTION_PARALLEL_MIN {
        return (0..output_len).into_par_iter().map(|index| input[index & mask]).collect();
    }
    (0..output_len).map(|index| input[index & mask]).collect()
}

fn projection_product_into<B: ShortBaseField>(
    output: &mut [B::Extension], input: &[B::Extension], alpha: &[B],
) {
    debug_assert_eq!(output.len(), input.len());
    debug_assert_eq!(output.len(), alpha.len());
    #[cfg(feature = "parallel")]
    if output.len() >= PROJECTION_PARALLEL_MIN {
        output.par_iter_mut().zip(input.par_iter()).zip(alpha.par_iter())
            .for_each(|((target, value), coefficient)| *target = value.mul_base(*coefficient));
        return;
    }
    output.iter_mut().zip(input).zip(alpha)
        .for_each(|((target, value), coefficient)| *target = value.mul_base(*coefficient));
}

fn projection_scale_in_place<B: ShortBaseField>(values: &mut [B::Extension], alpha: &[B]) {
    debug_assert_eq!(values.len(), alpha.len());
    #[cfg(feature = "parallel")]
    if values.len() >= PROJECTION_PARALLEL_MIN {
        values.par_iter_mut().zip(alpha.par_iter())
            .for_each(|(value, coefficient)| *value = value.mul_base(*coefficient));
        return;
    }
    values.iter_mut().zip(alpha)
        .for_each(|(value, coefficient)| *value = value.mul_base(*coefficient));
}

/// Standalone projection WHT: upper layers split each butterfly into lane
/// strips, so the last global layer still uses the whole pool. Hadamard
/// dimensions commute, allowing high-to-low layers followed by cached tiles.
fn projection_wht_in_place<F: ShortFieldElement>(values: &mut [F]) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    #[cfg(feature = "parallel")]
    if values.len() >= PROJECTION_PARALLEL_MIN {
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<F>() == std::any::TypeId::of::<Mersenne127>()
            && crate::qafold_row_major::RowKernel::Avx512.supported()
        {
            // SAFETY: the concrete field is exactly Mersenne127. Transfer the
            // exclusive borrow for this call without changing length or alignment.
            let values = unsafe {
                std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<Mersenne127>(), values.len())
            };
            return crate::qafold_row_major::wht_projection_512(values);
        }
        const TILE: usize = 1 << 12;
        const STRIP: usize = 1 << 10;
        let mut block_len = values.len();
        while block_len > TILE {
            values.par_chunks_mut(block_len).for_each(|block| {
                let (left, right) = block.split_at_mut(block_len / 2);
                left.par_chunks_mut(STRIP).zip(right.par_chunks_mut(STRIP))
                    .for_each(|(left, right)| F::wht_butterflies(left, right, true));
            });
            block_len /= 2;
        }
        return values.par_chunks_mut(TILE)
            .try_for_each(|tile| short_wht_fused_in_place(tile, 4, true));
    }
    short_wht_fused_in_place(values, 4, true)
}

/// Applies an unnormalized Walsh--Hadamard transform in place.
pub fn short_wht_in_place<F: ShortFieldElement>(values: &mut [F]) -> Result<(), Error> {
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    let mut half = 1usize;
    while half < values.len() {
        let block_len = half.checked_mul(2).ok_or(Error::EncodingError)?;
        #[cfg(feature = "parallel")]
        values.par_chunks_mut(block_len).for_each(|block| {
            for index in 0..half {
                let left = block[index];
                let right = block[index + half];
                block[index] = left + right;
                block[index + half] = left - right;
            }
        });
        #[cfg(not(feature = "parallel"))]
        values.chunks_mut(block_len).for_each(|block| {
            for index in 0..half {
                let left = block[index];
                let right = block[index + half];
                block[index] = left + right;
                block[index + half] = left - right;
            }
        });
        half = block_len;
    }
    Ok(())
}

/// Fuses the low twelve WHT stages within a tile; callers parallelize over columns.
/// Uses canonical field arithmetic and no additional storage.
pub fn short_wht_blocked_in_place<F: ShortFieldElement>(values: &mut [F]) -> Result<(), Error> {
    static OPTIONS: std::sync::OnceLock<(usize, bool)> = std::sync::OnceLock::new();
    let &(radix, simd) = OPTIONS.get_or_init(|| {
        let radix = match std::env::var("QA_WHT_RADIX").as_deref() {
            Ok("2") => 2, Ok("8") => 8, _ => 4,
        };
        (radix, std::env::var("QA_WHT_SIMD").as_deref() == Ok("auto"))
    });
    short_wht_fused_in_place(values, radix, simd)
}

/// Cache-local high-stage fusion, preserving the natural WHT output order.
/// Radix two is the original blocked transform; SIMD is runtime-dispatched.
pub fn short_wht_fused_in_place<F: ShortFieldElement>(
    values: &mut [F], radix: usize, simd: bool,
) -> Result<(), Error> {
    if !matches!(radix, 2 | 4 | 8) {
        return Err(Error::EncodingError);
    }
    if values.is_empty() || !values.len().is_power_of_two() {
        return Err(Error::EncodingError);
    }
    const TILE: usize = 1 << 12;
    for tile in values.chunks_mut(TILE) {
        let mut half = 1usize;
        while half < tile.len() {
            let block_len = half * 2;
            for block in tile.chunks_mut(block_len) {
                let (left, right) = block.split_at_mut(half);
                F::wht_butterflies(left, right, simd);
            }
            half = block_len;
        }
    }
    let mut half = TILE;
    while half < values.len() {
        let lanes = radix.min(values.len() / half);
        let block_len = half * lanes;
        for block in values.chunks_mut(block_len) {
            if lanes == 2 {
                let (left, right) = block.split_at_mut(half);
                F::wht_butterflies(left, right, simd);
                continue;
            }
            // Keep all participating slices hot across two or three stages.
            for offset in (0..half).step_by(128) {
                let width = 128.min(half - offset);
                let mut stride = 1;
                while stride < lanes {
                    for group in (0..lanes).step_by(2 * stride) {
                        for lane in group..group + stride {
                            let (lower, upper) = block.split_at_mut((lane + stride) * half);
                            F::wht_butterflies(
                                &mut lower[lane * half + offset..lane * half + offset + width],
                                &mut upper[offset..offset + width], simd,
                            );
                        }
                    }
                    stride *= 2;
                }
            }
        }
        half = block_len;
    }
    Ok(())
}

fn apply_base_spectrum_in_place<B: ShortBaseField>(
    spectrum: &mut [B],
    alpha: &[B],
) -> Result<(), Error> {
    spectrum
        .iter_mut()
        .zip(alpha)
        .for_each(|(value, coefficient)| *value *= *coefficient);
    short_wht_blocked_in_place(spectrum)
}

fn encode_remaining_base_blocks<B: ShortBaseField>(
    spectrum: &[B],
    remaining_blocks: &mut [B],
    alphas: &[Vec<B>],
) -> Result<(), Error> {
    let message_len = spectrum.len();
    if alphas.len() == 1 {
        for ((target, value), coefficient) in remaining_blocks.iter_mut().zip(spectrum).zip(&alphas[0]) {
            *target = *value * *coefficient;
        }
        return short_wht_blocked_in_place(remaining_blocks);
    }
    #[cfg(feature = "parallel")]
    remaining_blocks
        .par_chunks_mut(message_len)
        .zip(alphas.par_iter())
        .try_for_each(|(block, alpha)| {
            block
                .iter_mut()
                .zip(spectrum)
                .zip(alpha)
                .for_each(|((target, value), coefficient)| {
                    *target = *value * *coefficient;
                });
            short_wht_blocked_in_place(block)
        })?;
    #[cfg(not(feature = "parallel"))]
    remaining_blocks
        .chunks_mut(message_len)
        .zip(alphas)
        .try_for_each(|(block, alpha)| {
            block
                .iter_mut()
                .zip(spectrum)
                .zip(alpha)
                .for_each(|((target, value), coefficient)| {
                    *target = *value * *coefficient;
                });
            short_wht_blocked_in_place(block)
        })?;
    Ok(())
}

fn encode_remaining_extension_blocks<B: ShortBaseField>(
    spectrum: &[B::Extension],
    remaining_blocks: &mut [B::Extension],
    alphas: &[Vec<B>],
    wht: fn(&mut [B::Extension]) -> Result<(), Error>,
) -> Result<(), Error> {
    let message_len = spectrum.len();
    if alphas.len() == 1 {
        for ((target, value), coefficient) in remaining_blocks.iter_mut().zip(spectrum).zip(&alphas[0]) {
            *target = value.mul_base(*coefficient);
        }
        return wht(remaining_blocks);
    }
    #[cfg(feature = "parallel")]
    remaining_blocks
        .par_chunks_mut(message_len)
        .zip(alphas.par_iter())
        .try_for_each(|(block, alpha)| {
            block
                .iter_mut()
                .zip(spectrum)
                .zip(alpha)
                .for_each(|((target, value), coefficient)| {
                    *target = value.mul_base(*coefficient);
                });
            wht(block)
        })?;
    #[cfg(not(feature = "parallel"))]
    remaining_blocks
        .chunks_mut(message_len)
        .zip(alphas)
        .try_for_each(|(block, alpha)| {
            block
                .iter_mut()
                .zip(spectrum)
                .zip(alpha)
                .for_each(|((target, value), coefficient)| {
                    *target = value.mul_base(*coefficient);
                });
            wht(block)
        })?;
    Ok(())
}

fn derive_level_seed(seed: &[u8; 32], level: usize) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    update_hash_frame(&mut hasher, b"domain", b"qafold-short/qa-level-seed/v1");
    update_hash_frame(&mut hasher, b"master-seed", seed);
    update_hash_frame(&mut hasher, b"level", &(level as u64).to_le_bytes());
    *hasher.finalize().as_bytes()
}

fn sample_generator_element<B: ShortBaseField>(
    seed: &[u8; 32],
    message_len: usize,
    index: usize,
    block: usize,
    row: usize,
    nonzero_frequency: bool,
) -> Result<B, Error> {
    let range = 1u128 << 64;
    let modulus = B::MODULUS as u128;
    let alphabet_size = if nonzero_frequency {
        modulus - 1
    } else {
        modulus
    };
    let acceptance_limit = range - range % alphabet_size;
    for attempt in 0..u64::MAX {
        let mut hasher = blake3::Hasher::new();
        update_hash_frame(
            &mut hasher,
            b"domain",
            if nonzero_frequency {
                b"qafold-short/qa-generator-frequency-nonzero/v2"
            } else {
                b"qafold-short/qa-generator-coefficient/v1"
            },
        );
        update_hash_frame(&mut hasher, b"field-name", B::NAME.as_bytes());
        update_hash_frame(&mut hasher, b"modulus", &B::canonical_modulus_bytes());
        update_hash_frame(&mut hasher, b"seed", seed);
        for (label, value) in [
            (b"message-length".as_slice(), message_len),
            (b"index".as_slice(), index),
            (b"block".as_slice(), block),
            (b"row".as_slice(), row),
        ] {
            update_hash_frame(&mut hasher, label, &(value as u64).to_le_bytes());
        }
        update_hash_frame(&mut hasher, b"attempt", &attempt.to_le_bytes());
        let digest = hasher.finalize();
        if B::MODULUS > u64::MAX as u128 {
            if nonzero_frequency {
                return Err(Error::EncodingError);
            }
            for lane in digest.as_bytes().chunks_exact(16) {
                if let Some(value) = B::from_uniform_bytes(lane) {
                    return Ok(value);
                }
            }
            continue;
        }
        for lane in digest.as_bytes().chunks_exact(8) {
            let candidate =
                u64::from_le_bytes(lane.try_into().map_err(|_| Error::EncodingError)?) as u128;
            if candidate < acceptance_limit {
                return B::from_canonical_u64_checked(
                    (candidate % alphabet_size) as u64 + u64::from(nonzero_frequency),
                )
                .ok_or(Error::EncodingError);
            }
        }
    }
    Err(Error::EncodingError)
}

fn qa_generator_digest<B: ShortBaseField>(alphas: &[Vec<B>]) -> Result<[u8; 32], Error> {
    let mut hasher = blake3::Hasher::new();
    update_hash_frame(&mut hasher, b"domain", b"qafold-short/qa-generator/v1");
    update_hash_frame(&mut hasher, b"field-name", B::NAME.as_bytes());
    update_hash_frame(&mut hasher, b"modulus", &B::canonical_modulus_bytes());
    update_hash_frame(
        &mut hasher,
        b"columns",
        &(alphas.len() as u64).to_le_bytes(),
    );
    let rows = alphas.first().map(Vec::len).unwrap_or_default();
    update_hash_frame(&mut hasher, b"rows", &(rows as u64).to_le_bytes());
    let mut encoded = vec![0u8; B::CANONICAL_BYTES];
    for (column, alpha) in alphas.iter().enumerate() {
        update_hash_frame(&mut hasher, b"column", &(column as u64).to_le_bytes());
        for value in alpha {
            value.write_canonical_bytes(&mut encoded)?;
            update_hash_frame(&mut hasher, b"coefficient", &encoded);
        }
    }
    Ok(*hasher.finalize().as_bytes())
}

fn qa_sequence_generator_digest<B: ShortBaseField>(codes: &[ShortQaCode<B>]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    update_hash_frame(
        &mut hasher,
        b"domain",
        b"qafold-short/qa-sequence-generators/v1",
    );
    update_hash_frame(&mut hasher, b"levels", &(codes.len() as u64).to_le_bytes());
    for (level, code) in codes.iter().enumerate() {
        update_hash_frame(&mut hasher, b"level", &(level as u64).to_le_bytes());
        update_hash_frame(
            &mut hasher,
            b"message-length",
            &(code.message_len() as u64).to_le_bytes(),
        );
        update_hash_frame(&mut hasher, b"index", &(code.index() as u64).to_le_bytes());
        update_hash_frame(&mut hasher, b"generator", &code.generator_digest());
    }
    *hasher.finalize().as_bytes()
}

fn update_hash_frame(hasher: &mut blake3::Hasher, label: &[u8], bytes: &[u8]) {
    hasher.update(&(label.len() as u64).to_le_bytes());
    hasher.update(label);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

#[inline]
fn mix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[inline]
fn karatsuba_2(left: [Prime65521; 2], right: [Prime65521; 2]) -> [Prime65521; 3] {
    let low = left[0] * right[0];
    let high = left[1] * right[1];
    let middle = (left[0] + left[1]) * (right[0] + right[1]) - low - high;
    [low, middle, high]
}

#[inline]
fn karatsuba_4(left: [Prime65521; 4], right: [Prime65521; 4]) -> [Prime65521; 7] {
    let left_low = [left[0], left[1]];
    let left_high = [left[2], left[3]];
    let right_low = [right[0], right[1]];
    let right_high = [right[2], right[3]];
    let low = karatsuba_2(left_low, right_low);
    let high = karatsuba_2(left_high, right_high);
    let middle = karatsuba_2(
        [left[0] + left[2], left[1] + left[3]],
        [right[0] + right[2], right[1] + right[3]],
    );
    let mut output = [Prime65521::zero(); 7];
    for index in 0..3 {
        output[index] += low[index];
        output[index + 4] += high[index];
        output[index + 2] += middle[index] - low[index] - high[index];
    }
    output
}

#[inline]
fn karatsuba_8(left: [Prime65521; 8], right: [Prime65521; 8]) -> [Prime65521; 15] {
    let left_low: [Prime65521; 4] = left[..4].try_into().unwrap();
    let left_high: [Prime65521; 4] = left[4..].try_into().unwrap();
    let right_low: [Prime65521; 4] = right[..4].try_into().unwrap();
    let right_high: [Prime65521; 4] = right[4..].try_into().unwrap();
    let low = karatsuba_4(left_low, right_low);
    let high = karatsuba_4(left_high, right_high);
    let middle = karatsuba_4(
        array::from_fn(|index| left_low[index] + left_high[index]),
        array::from_fn(|index| right_low[index] + right_high[index]),
    );
    let mut output = [Prime65521::zero(); 15];
    for index in 0..7 {
        output[index] += low[index];
        output[index + 8] += high[index];
        output[index + 4] += middle[index] - low[index] - high[index];
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn sparse_projection_accumulates_repeated_rows_in_both_blocks() {
        let n = 1 << 14;
        let code = ShortQaCode::<Mersenne127>::sample_systematic(n, 2, test_seed(270)).unwrap();
        let rows = [0, n - 1, 0, n, n + 1, 2 * n - 1, n + 1];
        let mut dense = vec![Mersenne127::from(0u64); 2 * n];
        let samples: Vec<_> = rows.into_iter().enumerate().map(|(i, r)| {
            let a = Mersenne127::from(i as u64 + 1);
            dense[r] += a;
            (r, a)
        }).collect();
        let got = code.project_selected_rows(samples.into_iter()).unwrap();
        assert_eq!(got, code.generator_left_projection_legacy(&dense).unwrap());
        assert!(code.project_selected_rows([(2 * n, Mersenne127::from(1u64))].into_iter()).is_err());
    }

    #[test]
    fn blocked_tensor_weights_preserve_msb_first_order() {
        for log in [0, 13, 14, 15, 18] {
            let point: Vec<_> = (0..log).map(|i| Mersenne127::from((i + 3) as u64)).collect();
            let mut expected = vec![Mersenne127::from(1u64)];
            for x in &point {
                expected = expected.iter().flat_map(|&a| [a, a * x]).collect();
            }
            assert_eq!(short_tensor_weights(&point), expected);
        }
    }

    fn check_standalone_projection_paths<B: ShortBaseField>() {
        let mut rng = StdRng::seed_from_u64(0x5141_5052_4f4a_5634);
        for length in [1, 2, 256, 1 << 14, 1 << 16] {
            for index in [2, 4] {
                let systematic = ShortQaCode::<B>::sample_systematic(length, index, test_seed(271)).unwrap();
                assert!(systematic.has_systematic_first_block());
                let mut columns = (0..index).map(|_| {
                    (0..length).map(|_| B::sample_uniform(&mut rng)).collect::<Vec<_>>()
                }).collect::<Vec<_>>();
                // Force a non-identity first group-algebra coefficient vector.
                columns[0][0] = B::from_u64(2);
                let general = ShortQaCode::<B>::from_group_algebra(columns).unwrap();
                assert!(!general.has_systematic_first_block());
                for code in [systematic, general] {
                    let right = (0..length).map(|_| B::Extension::from_basis_coefficients_fn(|_| {
                        B::sample_uniform(&mut rng)
                    })).collect::<Vec<_>>();
                    let left = (0..length * index).map(|_| B::Extension::from_basis_coefficients_fn(|_| {
                        B::sample_uniform(&mut rng)
                    })).collect::<Vec<_>>();
                    let expected_right = code.generator_right_projection_legacy(&right).unwrap();
                    let actual_right = code.generator_right_projection_optimized(&right).unwrap();
                    assert_eq!(actual_right, expected_right, "right: length={length}, index={index}");
                    let expected_left = code.generator_left_projection_legacy(&left).unwrap();
                    let actual_left = code.generator_left_projection_optimized(&left).unwrap();
                    assert_eq!(actual_left, expected_left, "left: length={length}, index={index}");
                    let lhs = left.iter().zip(&actual_right).fold(B::Extension::zero(), |sum, (a, b)| sum + *a * *b);
                    let rhs = actual_left.iter().zip(&right).fold(B::Extension::zero(), |sum, (a, b)| sum + *a * *b);
                    assert_eq!(lhs, rhs);
                    assert!(code.generator_right_projection_optimized(&right[..length - 1]).is_err());
                    assert!(code.generator_left_projection_optimized(&left[..left.len() - 1]).is_err());
                }
            }
        }
    }

    #[test]
    fn standalone_generator_projections_preserve_reference() {
        check_standalone_projection_paths::<Mersenne127>();
        check_standalone_projection_paths::<Prime65521>();
        assert!(projection_wht_in_place::<Mersenne127>(&mut []).is_err());
        assert!(projection_wht_in_place(&mut [Mersenne127::zero(); 3]).is_err());
    }

    fn test_seed(value: u64) -> [u8; 32] {
        let mut seed = [0u8; 32];
        seed[..8].copy_from_slice(&value.to_le_bytes());
        seed
    }

    fn check_sampler_and_generator<B: ShortBaseField>(expected: [u64; 4]) {
        assert_eq!(B::canonical_modulus_bytes(), (B::MODULUS as u64).to_le_bytes());
        let mut actual_rng = StdRng::seed_from_u64(129);
        let mut reference_rng = actual_rng.clone();
        for _ in 0..128 {
            let expected_uniform = loop {
                let candidate = reference_rng.next_u64() as u128;
                let range = 1u128 << 64;
                if candidate < range - range % B::MODULUS {
                    break candidate % B::MODULUS;
                }
            };
            assert_eq!(B::sample_uniform(&mut actual_rng).to_canonical_u128(), expected_uniform);
        }
        for (row, expected) in expected.into_iter().enumerate() {
            let value = sample_generator_element::<B>(
                &test_seed(71), 16, 2, 1, row, B::NONZERO_QA_SAMPLING,
            ).unwrap();
            assert_eq!(value.to_canonical_u64(), expected);
        }
    }

    #[test]
    fn short_fields_match_blake3_generator_vectors() {
        check_sampler_and_generator::<Prime65521>([35_625, 27_172, 64_944, 29_746]);
        check_sampler_and_generator::<Mersenne31>([
            491_968_781,
            22_653_271,
            1_483_147_576,
            1_777_226_209,
        ]);
        check_sampler_and_generator::<Goldilocks>([
            16_011_892_851_659_669_711,
            10_792_438_918_884_461_132,
            18_171_356_595_575_354_399,
            9_543_706_714_902_557_765,
        ]);
    }

    #[test]
    fn short_sequence_defaults_to_all_two() {
        let indices = (0..4)
            .map(|level| qafold_short_index_for_level::<Goldilocks>(level, 4).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(indices, vec![2, 2, 2, 2]);
    }

    fn check_base_field<B: ShortBaseField>() {
        for left in 0..128u64 {
            for right in 1..128u64 {
                let a = B::from_u64(left * 7919 + 17);
                let b = B::from_u64(right * 6553 + 29);
                assert_eq!((a + b) - b, a);
                assert_eq!(b * b.try_inverse().unwrap(), B::one());
            }
        }
    }

    fn check_extension_field<B: ShortBaseField>() {
        let a =
            B::Extension::from_basis_coefficients_fn(|index| B::from_u64(index as u64 * 17 + 3));
        let b =
            B::Extension::from_basis_coefficients_fn(|index| B::from_u64(index as u64 * 29 + 5));
        assert_eq!((a + b) - b, a);
        assert_eq!(a * a.try_inverse().unwrap(), B::Extension::one());
        let scalar = B::from_u64(41);
        assert_eq!(a.mul_base(scalar), a * B::Extension::from_base(scalar));
    }

    fn check_canonical_codec<B: ShortBaseField>() {
        for canonical in [0, 1, B::MODULUS - 1] {
            let value = B::from_canonical_u128_checked(canonical).unwrap();
            assert_eq!(value.to_canonical_u128(), canonical);
            let mut encoded = vec![0u8; B::CANONICAL_BYTES];
            value.write_canonical_bytes(&mut encoded).unwrap();
            assert_eq!(B::from_canonical_bytes(&encoded), Some(value));
        }
        assert!(B::from_canonical_u128_checked(B::MODULUS).is_none());
        let modulus_bytes = B::MODULUS.to_le_bytes();
        assert!(B::from_canonical_bytes(&modulus_bytes[..B::CANONICAL_BYTES]).is_none());
        assert!(B::from_canonical_bytes(&[]).is_none());

        let extension =
            B::Extension::from_basis_coefficients_fn(|index| B::from_u64(index as u64 * 41 + 13));
        assert_eq!(extension.basis_coefficients().len(), B::EXTENSION_DEGREE);
        let mut encoded = vec![0u8; B::Extension::canonical_byte_len()];
        extension.write_canonical_bytes(&mut encoded).unwrap();
        assert_eq!(
            B::Extension::from_canonical_bytes(&encoded),
            Some(extension)
        );
        assert!(B::Extension::from_canonical_bytes(&encoded[..encoded.len() - 1]).is_none());
    }

    fn check_generator_projections<B: ShortBaseField>() {
        let code = ShortQaCode::<B>::sample_systematic(8, 2, test_seed(71)).unwrap();
        let generator_columns = (0..code.message_len())
            .map(|column| {
                let mut basis = vec![B::zero(); code.message_len()];
                basis[column] = B::one();
                let mut encoded = vec![B::zero(); code.codeword_len().unwrap()];
                code.encode_base_into(&basis, &mut encoded).unwrap();
                encoded
                    .into_iter()
                    .map(B::Extension::from_base)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let right = (0..code.message_len())
            .map(|index| {
                B::Extension::from_basis_coefficients_fn(|coefficient| {
                    B::from_u64((index * B::EXTENSION_DEGREE + coefficient + 3) as u64)
                })
            })
            .collect::<Vec<_>>();
        let expected_right = (0..code.codeword_len().unwrap())
            .map(|row| {
                generator_columns
                    .iter()
                    .zip(&right)
                    .map(|(column, value)| column[row] * *value)
                    .fold(B::Extension::zero(), |sum, value| sum + value)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            code.generator_right_projection_extension(&right).unwrap(),
            expected_right
        );

        let left = (0..code.codeword_len().unwrap())
            .map(|index| {
                B::Extension::from_basis_coefficients_fn(|coefficient| {
                    B::from_u64((index * 7 + coefficient + 5) as u64)
                })
            })
            .collect::<Vec<_>>();
        let expected_left = generator_columns
            .iter()
            .map(|column| {
                left.iter()
                    .zip(column)
                    .map(|(value, generator)| *value * *generator)
                    .fold(B::Extension::zero(), |sum, value| sum + value)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            code.generator_left_projection_extension(&left).unwrap(),
            expected_left
        );

        let left_point = (0..code.codeword_len().unwrap().ilog2() as usize)
            .map(|index| B::Extension::from_base(B::from_u64(index as u64 + 2)))
            .collect::<Vec<_>>();
        let right_point = (0..code.message_len().ilog2() as usize)
            .map(|index| B::Extension::from_base(B::from_u64(index as u64 + 11)))
            .collect::<Vec<_>>();
        let left_weights = short_tensor_weights(&left_point);
        let right_weights = short_tensor_weights(&right_point);
        let expected_mle = generator_columns
            .iter()
            .zip(&right_weights)
            .flat_map(|(column, right_weight)| {
                left_weights
                    .iter()
                    .zip(column)
                    .map(move |(left_weight, generator)| *left_weight * *generator * *right_weight)
            })
            .fold(B::Extension::zero(), |sum, value| sum + value);
        assert_eq!(
            code.evaluate_generator_mle_extension(&left_point, &right_point)
                .unwrap(),
            expected_mle
        );
    }

    fn check_systematic_lift<B: ShortBaseField>() {
        let code = ShortQaCode::<B>::sample_systematic(16, 2, test_seed(7)).unwrap();
        let message = (0..16)
            .map(|index| B::from_u64(index as u64 + 1))
            .collect::<Vec<_>>();
        let mut base_codeword = vec![B::zero(); 32];
        code.encode_base_into(&message, &mut base_codeword).unwrap();
        assert_eq!(&base_codeword[..16], message.as_slice());

        let extension_message = message
            .iter()
            .copied()
            .map(B::Extension::from_base)
            .collect::<Vec<_>>();
        let extension_codeword = code.encode_extension(&extension_message).unwrap();
        let lifted_base = base_codeword
            .into_iter()
            .map(B::Extension::from_base)
            .collect::<Vec<_>>();
        assert_eq!(extension_codeword, lifted_base);
    }

    fn extension_test_value<B: ShortBaseField>(value: usize) -> B::Extension {
        B::Extension::from_basis_coefficients_fn(|coefficient| {
            B::from_u64((value * B::EXTENSION_DEGREE + coefficient + 1) as u64)
        })
    }

    fn check_random_foldable_code<B: ShortBaseField>(seed: u64) {
        let target = ShortQaCode::<B>::sample_systematic(4, 2, test_seed(seed ^ 7)).unwrap();
        let mut rng = StdRng::seed_from_u64(seed);
        let derived = ShortQaRandomFoldableCode::<B>::sample(3, &target, 4, &mut rng).unwrap();
        assert_eq!(derived.target_level(), 3);
        assert_eq!(derived.layers(), 2);
        assert_eq!(derived.message_len(&target).unwrap(), 16);
        assert_eq!(derived.codeword_len(&target).unwrap(), 32);
        assert_eq!(derived.diagonal(1).unwrap().len(), 8);
        assert_eq!(derived.diagonal(2).unwrap().len(), 16);
        assert!(derived
            .diagonal(1)
            .unwrap()
            .iter()
            .chain(derived.diagonal(2).unwrap())
            .all(|value| *value != B::zero()));

        let mut repeated_rng = StdRng::seed_from_u64(seed);
        let repeated =
            ShortQaRandomFoldableCode::<B>::sample(3, &target, 4, &mut repeated_rng).unwrap();
        assert_eq!(derived.diagonals, repeated.diagonals);

        let message = (0..derived.message_len(&target).unwrap())
            .map(extension_test_value::<B>)
            .collect::<Vec<_>>();
        let encoded = derived.encode_extension(&target, &message).unwrap();
        assert_eq!(
            derived
                .right_projection_extension(&target, &message)
                .unwrap(),
            encoded
        );
        let first_layer_message = &message[..target.message_len() * 2];
        assert_eq!(
            derived
                .right_projection_extension_with_layers(&target, first_layer_message, 1)
                .unwrap()
                .len(),
            target.codeword_len().unwrap() * 2
        );

        let base_message = (0..derived.message_len(&target).unwrap())
            .map(|index| B::from_u64(index as u64 + 3))
            .collect::<Vec<_>>();
        let base_encoded = derived.encode_base(&target, &base_message).unwrap();
        for prefix_len in [1, target.message_len() + 1, base_message.len() - 1] {
            let mut padded = vec![B::zero(); base_message.len()];
            padded[..prefix_len].copy_from_slice(&base_message[..prefix_len]);
            let expected = derived.encode_base(&target, &padded).unwrap();
            let mut actual = vec![B::zero(); expected.len()];
            derived
                .encode_base_implicit_zero_into(&target, &base_message[..prefix_len], &mut actual)
                .unwrap();
            assert_eq!(actual, expected);
        }
        let lifted_message = base_message
            .iter()
            .copied()
            .map(B::Extension::from_base)
            .collect::<Vec<_>>();
        let lifted_encoded = derived.encode_extension(&target, &lifted_message).unwrap();
        assert_eq!(
            lifted_encoded,
            base_encoded
                .into_iter()
                .map(B::Extension::from_base)
                .collect::<Vec<_>>()
        );

        let left = (0..encoded.len())
            .map(|index| extension_test_value::<B>(index + 37))
            .collect::<Vec<_>>();
        let projected = derived.left_projection_extension(&target, &left).unwrap();
        assert_eq!(projected.len(), message.len());
        let encoded_inner_product = left
            .iter()
            .zip(&encoded)
            .map(|(left, right)| *left * *right)
            .fold(B::Extension::zero(), |sum, value| sum + value);
        let projected_inner_product = projected
            .iter()
            .zip(&message)
            .map(|(left, right)| *left * *right)
            .fold(B::Extension::zero(), |sum, value| sum + value);
        assert_eq!(encoded_inner_product, projected_inner_product);
    }

    fn check_generator_reduction<B: ShortBaseField>(seed: u64) {
        let code = ShortQaCode::<B>::sample_systematic(8, 2, test_seed(seed)).unwrap();
        let left_point = (0..code.codeword_len().unwrap().ilog2() as usize)
            .map(|index| extension_test_value::<B>(index + 2))
            .collect::<Vec<_>>();
        let right_point = (0..code.message_len().ilog2() as usize)
            .map(|index| extension_test_value::<B>(index + 19))
            .collect::<Vec<_>>();
        let value = code
            .evaluate_generator_mle_extension(&left_point, &right_point)
            .unwrap();
        let claim = ShortQaMatrixClaim {
            value,
            point: (left_point, right_point),
        };
        let prover = code.reduce_prover(&claim).unwrap();
        let verifier = ShortQaCode::<B>::verify_as_subprotocol(8, 2, &claim).unwrap();
        assert!(prover.ok);
        assert_eq!(prover, verifier);
        assert_eq!(prover.alpha_claim.value * prover.normalization, claim.value);

        let row_weights = short_tensor_weights(&prover.alpha_claim.point.0);
        let column_weights = short_tensor_weights(&prover.alpha_claim.point.1);
        let alpha_value = code
            .alphas()
            .iter()
            .zip(column_weights)
            .map(|(column, column_weight)| {
                column_weight
                    * column
                        .iter()
                        .zip(&row_weights)
                        .map(|(value, row_weight)| row_weight.mul_base(*value))
                        .fold(B::Extension::zero(), |sum, value| sum + value)
            })
            .fold(B::Extension::zero(), |sum, value| sum + value);
        assert_eq!(alpha_value, prover.alpha_claim.value);

        let mut false_claim = claim;
        false_claim.value += B::Extension::one();
        assert!(!code.reduce_prover(&false_claim).unwrap().ok);
    }

    fn checked_rf_distance<B: ShortBaseField>(
        code: &ShortQaCode<B>,
        security_bits: usize,
        rf_layers: usize,
    ) -> Option<f64> {
        let base = code.proximity_distance_bound(security_bits).unwrap();
        let expected = rf_extended_relative_distance(
            base.relative_distance,
            code.codeword_len().unwrap(),
            rf_layers,
            (B::MODULUS as f64).log2(),
            code.query_security_bits(security_bits).unwrap(),
        );
        match (code.distance_after_rf(security_bits, rf_layers), expected) {
            (Ok(actual), Ok(expected)) => {
                assert_eq!(actual.relative_distance.to_bits(), expected.to_bits());
                Some(actual.relative_distance)
            }
            (Err(Error::InvalidParameters(_)), Err(Error::InvalidParameters(_))) => None,
            (actual, expected) => panic!(
                "RF distance mismatch for {}: actual={actual:?} expected={expected:?}",
                B::NAME
            ),
        }
    }

    fn schoolbook_prime65521_extension_product(
        left: Prime65521Ext8,
        right: Prime65521Ext8,
    ) -> Prime65521Ext8 {
        let mut coefficients = [Prime65521::zero(); 15];
        for (left_degree, left_value) in left.coefficients().iter().enumerate() {
            for (right_degree, right_value) in right.coefficients().iter().enumerate() {
                coefficients[left_degree + right_degree] += *left_value * *right_value;
            }
        }
        let mut reduced: [Prime65521; 8] = coefficients[..8].try_into().unwrap();
        for degree in 8..15 {
            reduced[degree - 8] += coefficients[degree] * Prime65521::from_u64(17);
        }
        Prime65521Ext8::new(reduced)
    }

    #[test]
    fn all_base_fields_are_fields() {
        check_base_field::<Prime65521>();
        check_base_field::<Mersenne31>();
        check_base_field::<Goldilocks>();
    }

    #[test]
    fn all_extensions_are_fields() {
        check_extension_field::<Prime65521>();
        check_extension_field::<Mersenne31>();
        check_extension_field::<Goldilocks>();
    }

    #[test]
    fn canonical_codecs_round_trip_and_reject_noncanonical_values() {
        check_canonical_codec::<Prime65521>();
        check_canonical_codec::<Mersenne31>();
        check_canonical_codec::<Goldilocks>();
    }

    #[test]
    fn prime65521_fast_products_match_reference_arithmetic() {
        assert_eq!(core::mem::size_of::<Prime65521>(), 2);
        assert_eq!(core::mem::size_of::<Prime65521Ext8>(), 16);
        let generator = Prime65521::from_u64(17);
        for factor in [2, 3, 5, 7, 13] {
            assert_ne!(
                generator.pow_u64((Prime65521::MODULUS as u64 - 1) / factor),
                Prime65521::one()
            );
        }
        assert_eq!(
            generator.pow_u64((Prime65521::MODULUS as u64 - 1) / 8),
            Prime65521Ext8::FROBENIUS_ROOT
        );
        for sample in 0..256u64 {
            let left_base = mix64(sample ^ 17) % Prime65521::MODULUS as u64;
            let right_base = mix64(sample ^ 29) % Prime65521::MODULUS as u64;
            assert_eq!(
                (Prime65521::from_u64(left_base) * Prime65521::from_u64(right_base)).as_u16()
                    as u64,
                left_base * right_base % Prime65521::MODULUS as u64,
            );

            let left = Prime65521Ext8::new(array::from_fn(|degree| {
                Prime65521::from_u64(mix64(sample ^ degree as u64))
            }));
            let right = Prime65521Ext8::new(array::from_fn(|degree| {
                Prime65521::from_u64(mix64(sample ^ 0x8000 ^ degree as u64))
            }));
            assert_eq!(
                left * right,
                schoolbook_prime65521_extension_product(left, right)
            );
            let mut expected_frobenius = Prime65521Ext8::one();
            let mut power = left;
            let mut exponent = Prime65521::MODULUS as u64;
            while exponent != 0 {
                if exponent & 1 == 1 {
                    expected_frobenius *= power;
                }
                power *= power;
                exponent >>= 1;
            }
            assert_eq!(left.frobenius(), expected_frobenius);
            assert_eq!(left * left.try_inverse().unwrap(), Prime65521Ext8::one());
        }
    }

    #[test]
    fn lifted_qa_encoding_matches_base_encoding() {
        check_systematic_lift::<Prime65521>();
        check_systematic_lift::<Mersenne31>();
        check_systematic_lift::<Goldilocks>();
    }

    #[test]
    fn lifted_generator_helpers_match_explicit_matrices() {
        check_generator_projections::<Prime65521>();
        check_generator_projections::<Mersenne31>();
        check_generator_projections::<Goldilocks>();
    }

    #[test]
    fn random_foldable_encoding_and_projections_match_in_all_fields() {
        check_random_foldable_code::<Prime65521>(101);
        check_random_foldable_code::<Mersenne31>(103);
        check_random_foldable_code::<Goldilocks>(107);
    }

    #[test]
    fn generator_claim_reduces_to_base_stored_h_in_all_fields() {
        check_generator_reduction::<Prime65521>(109);
        check_generator_reduction::<Mersenne31>(113);
        check_generator_reduction::<Goldilocks>(127);
    }

    #[test]
    fn generator_seed_is_deterministic_and_domain_separated() {
        let seed = test_seed(0x5a17);
        let same_left = ShortQaCode::<Prime65521>::sample_systematic(16, 2, seed).unwrap();
        let same_right = ShortQaCode::<Prime65521>::sample_systematic(16, 2, seed).unwrap();
        assert_eq!(same_left.alphas(), same_right.alphas());
        assert_eq!(same_left.generator_digest(), same_right.generator_digest());

        let mut distinct_seed = seed;
        distinct_seed[31] = 1;
        let distinct = ShortQaCode::<Prime65521>::sample_systematic(16, 2, distinct_seed).unwrap();
        assert_ne!(same_left.alphas(), distinct.alphas());
        assert_ne!(same_left.generator_digest(), distinct.generator_digest());

        let row_zero = sample_generator_element::<Prime65521>(&seed, 16, 2, 1, 0, false).unwrap();
        let row_one = sample_generator_element::<Prime65521>(&seed, 16, 2, 1, 1, false).unwrap();
        let other_block =
            sample_generator_element::<Prime65521>(&seed, 16, 4, 2, 0, false).unwrap();
        assert_ne!(row_zero, row_one);
        assert_ne!(row_zero, other_block);
    }

    #[test]
    fn same_shape_distance_and_queries_use_each_base_field() {
        const MESSAGE_LEN: usize = 1024;
        const SECURITY_BITS: usize = 8;
        const RF_LAYERS: usize = 2;
        const AVAILABLE_ROWS: usize = MESSAGE_LEN * 2;

        let prime =
            ShortQaCode::<Prime65521>::sample_systematic(MESSAGE_LEN, 2, test_seed(3)).unwrap();
        let mersenne =
            ShortQaCode::<Mersenne31>::sample_systematic(MESSAGE_LEN, 2, test_seed(3)).unwrap();
        let goldilocks =
            ShortQaCode::<Goldilocks>::sample_systematic(MESSAGE_LEN, 2, test_seed(3)).unwrap();
        let prime_distance = prime.distance_bound(SECURITY_BITS).unwrap();
        let mersenne_distance = mersenne.distance_bound(SECURITY_BITS).unwrap();
        let goldilocks_distance = goldilocks.distance_bound(SECURITY_BITS).unwrap();
        assert!(prime_distance.relative_distance < mersenne_distance.relative_distance);
        assert!(mersenne_distance.relative_distance < goldilocks_distance.relative_distance);

        let wrong_prime_distance = qa_distance_bound_with_modulus_log2(
            MESSAGE_LEN,
            2,
            SECURITY_BITS,
            (Prime65521::MODULUS as f64).log2() * Prime65521::EXTENSION_DEGREE as f64,
        )
        .unwrap();
        assert!(prime_distance.relative_distance < wrong_prime_distance.relative_distance);

        let prime_rf = checked_rf_distance(&prime, SECURITY_BITS, RF_LAYERS);
        let mersenne_rf = checked_rf_distance(&mersenne, SECURITY_BITS, RF_LAYERS);
        let goldilocks_rf = checked_rf_distance(&goldilocks, SECURITY_BITS, RF_LAYERS);
        assert!(prime_rf.is_none());
        assert!(goldilocks_rf.is_some());
        let expected_queries = |distance: Option<f64>, bits: usize| {
            distance.map_or(AVAILABLE_ROWS, |distance| {
                queries_for_relative_distance(bits, distance)
                    .unwrap()
                    .min(AVAILABLE_ROWS)
            })
        };
        let expected_prime_queries = expected_queries(prime_rf, SECURITY_BITS);
        let expected_mersenne_queries = expected_queries(
            mersenne_rf,
            mersenne.query_security_bits(SECURITY_BITS).unwrap(),
        );
        let expected_goldilocks_queries = expected_queries(
            goldilocks_rf,
            goldilocks.query_security_bits(SECURITY_BITS).unwrap(),
        );
        assert_eq!(
            prime
                .num_queries(SECURITY_BITS, RF_LAYERS, AVAILABLE_ROWS)
                .unwrap(),
            expected_prime_queries
        );
        assert_eq!(
            mersenne
                .num_queries(SECURITY_BITS, RF_LAYERS, AVAILABLE_ROWS)
                .unwrap(),
            expected_mersenne_queries
        );
        assert_eq!(
            goldilocks
                .num_queries(SECURITY_BITS, RF_LAYERS, AVAILABLE_ROWS)
                .unwrap(),
            expected_goldilocks_queries
        );
        assert!(expected_prime_queries >= expected_mersenne_queries);
        assert!(expected_mersenne_queries >= expected_goldilocks_queries);
        assert_eq!(
            prime.num_queries(SECURITY_BITS, 6, AVAILABLE_ROWS).unwrap(),
            AVAILABLE_ROWS
        );
    }

    #[test]
    fn rate_four_recursive_distances_match_short_field_reference_sizes() {
        let mersenne =
            ShortQaCode::<Mersenne31>::sample_systematic(1 << 16, 4, test_seed(41)).unwrap();
        let mersenne_bound = mersenne.entropy_distance_bound().unwrap();
        assert!(mersenne_bound.relative_distance > 0.589_458_583);
        assert!(mersenne_bound.relative_distance < 0.589_458_585);
        assert_eq!(
            mersenne
                .num_queries(100, 0, mersenne.codeword_len().unwrap())
                .unwrap(),
            queries_for_relative_distance(
                108,
                mersenne
                    .proximity_distance_bound(100)
                    .unwrap()
                    .relative_distance,
            )
            .unwrap()
        );
        assert!(
            mersenne
                .proximity_distance_bound(100)
                .unwrap()
                .log2_failure_probability
                <= -108.0
        );

        let goldilocks =
            ShortQaCode::<Goldilocks>::sample_systematic(1 << 17, 4, test_seed(43)).unwrap();
        let goldilocks_bound = goldilocks.entropy_distance_bound().unwrap();
        assert!(goldilocks_bound.relative_distance > 0.669_286_663);
        assert!(goldilocks_bound.relative_distance < 0.669_286_665);
        assert_eq!(
            goldilocks
                .num_queries(100, 0, goldilocks.codeword_len().unwrap())
                .unwrap(),
            queries_for_relative_distance(
                108,
                goldilocks.proximity_distance_bound(100).unwrap().relative_distance,
            )
            .unwrap()
        );
        assert!(goldilocks.proximity_distance_bound(100).unwrap().log2_failure_probability <= -108.0);
    }

    #[test]
    fn streaming_pack_matches_direct_grouped_inner_product() {
        type B = Prime65521;
        let fold = ShortQaFold::<B>::new(1 << 14, 8, 2, test_seed(11)).unwrap();
        let mut streaming = vec![
            <B as ShortBaseField>::Extension::zero();
            fold.top_code().unwrap().codeword_len().unwrap()
        ];
        let mut direct = streaming.clone();
        for group in 0..fold.extension_columns() {
            let encoded = fold.encode_top_group(group, 19).unwrap();
            let challenges = (0..B::EXTENSION_DEGREE)
                .map(|coefficient| {
                    ShortQaFold::<B>::packing_challenge(
                        group * B::EXTENSION_DEGREE + coefficient,
                        23,
                    )
                })
                .collect::<Vec<_>>();
            fold.accumulate_top_group(&encoded, &challenges, &mut streaming)
                .unwrap();
            for row in 0..direct.len() {
                for (column, challenge) in encoded.iter().zip(&challenges) {
                    direct[row] += challenge.mul_base(column[row]);
                }
            }
        }
        assert_eq!(streaming, direct);
    }

    #[test]
    fn two_to_thirty_sequences_have_expected_short_top_shapes() {
        let prime65521 = ShortQaFold::<Prime65521>::new(1 << 30, 64, 2, test_seed(1)).unwrap();
        let mersenne = ShortQaFold::<Mersenne31>::new(1 << 30, 64, 2, test_seed(1)).unwrap();
        let goldilocks = ShortQaFold::<Goldilocks>::new(1 << 30, 64, 2, test_seed(1)).unwrap();
        assert_eq!(prime65521.top_code().unwrap().message_len(), 1 << 21);
        assert_eq!(mersenne.top_code().unwrap().message_len(), 1 << 22);
        assert_eq!(goldilocks.top_code().unwrap().message_len(), 1 << 23);
        assert_eq!(prime65521.codes().len(), 4);
        assert_eq!(mersenne.codes().len(), 4);
        assert_eq!(goldilocks.codes().len(), 4);
        assert_eq!(
            prime65521
                .codes()
                .iter()
                .map(ShortQaCode::index)
                .collect::<Vec<_>>(),
            vec![2, 2, 2, 2]
        );
        assert_eq!(
            mersenne
                .codes()
                .iter()
                .map(ShortQaCode::index)
                .collect::<Vec<_>>(),
            vec![2, 2, 2, 2]
        );
        assert_eq!(
            goldilocks
                .codes()
                .iter()
                .map(ShortQaCode::index)
                .collect::<Vec<_>>(),
            vec![2, 2, 2, 2]
        );
        assert_eq!(prime65521.rf_layers(), 6);
        assert!(prime65521.num_queries(3, 100, 1 << 22).unwrap() > 0);
        assert!(mersenne.num_queries(3, 100, 1 << 23).unwrap() > 0);
        assert!(goldilocks.num_queries(3, 100, 1 << 24).unwrap() > 0);
    }

    #[test]
    fn mersenne127_recursive_index_defaults_to_all_two_and_preserves_mixed() {
        let seed = test_seed(109);
        let mixed = ShortQaFold::<Mersenne127>::new_with_recursive_index(1024, 4, 2, 4, seed).unwrap();
        let explicit = ShortQaFold::<Mersenne127>::new_with_recursive_index(1024, 4, 2, 2, seed).unwrap();
        let all_two = ShortQaFold::<Mersenne127>::new(1024, 4, 2, seed).unwrap();
        assert_eq!(all_two.generator_digest(), explicit.generator_digest());
        assert_eq!(mixed.recursive_index(), 4);
        assert_eq!(all_two.recursive_index(), 2);
        assert_eq!(mixed.codes().iter().map(ShortQaCode::index).collect::<Vec<_>>(), vec![4, 4, 4, 2, 2]);
        assert_eq!(all_two.codes().iter().map(ShortQaCode::index).collect::<Vec<_>>(), vec![2; 5]);
        assert_ne!(mixed.generator_digest(), all_two.generator_digest());
        let mixed_top = mixed.top_code().unwrap();
        let all_two_top = all_two.top_code().unwrap();
        assert_eq!(mixed_top.generator_digest(), all_two_top.generator_digest());
        assert_eq!(mixed_top.alphas(), all_two_top.alphas());
        let message = (0..mixed_top.message_len())
            .map(|index| Mersenne127::from_u64(index as u64 + 1))
            .collect::<Vec<_>>();
        let mut mixed_word = vec![Mersenne127::zero(); mixed_top.codeword_len().unwrap()];
        let mut all_two_word = vec![Mersenne127::zero(); all_two_top.codeword_len().unwrap()];
        mixed_top.encode_base_into(&message, &mut mixed_word).unwrap();
        all_two_top.encode_base_into(&message, &mut all_two_word).unwrap();
        assert_eq!(mixed_word, all_two_word);
        for (old, new) in mixed.codes().iter().zip(all_two.codes()) {
            assert_eq!(old.message_len(), new.message_len());
            assert_eq!(new.codeword_len().unwrap(), 2 * new.message_len());
        }
        for invalid in [0, 1, 3, 8] {
            assert!(ShortQaFold::<Mersenne127>::new_with_recursive_index(1024, 4, 2, invalid, seed).is_err());
        }
    }

    #[test]
    fn all_two_default_and_explicit_mixed_are_distinct_for_every_backend() {
        fn check<B: ShortBaseField>() {
            let default = ShortQaFold::<B>::new(1024, 4, 2, [119; 32]).unwrap();
            let mixed = ShortQaFold::<B>::new_with_recursive_index(1024, 4, 2, 4, [119; 32]).unwrap();
            assert_eq!(default.recursive_index(), 2);
            assert!(default.codes().iter().all(|code| code.index() == 2));
            assert!(mixed.codes().iter().any(|code| code.index() == 4));
            assert_eq!(default.top_code().unwrap().alphas(), mixed.top_code().unwrap().alphas());
            assert_ne!(default.generator_digest(), mixed.generator_digest());
        }
        check::<Mersenne127>();
        check::<Goldilocks>();
        check::<Mersenne31>();
    }

    fn check_nonzero_sampling<B: ShortBaseField>() {
        let code = ShortQaCode::<B>::sample_systematic(64, 4, test_seed(105)).unwrap();
        let inverse_len = ShortBaseField::try_inverse(<B as ShortBaseField>::from_u64(64)).unwrap();
        assert!(code.alphas[0].iter().all(|value| *value == inverse_len));
        assert!(code
            .alphas
            .iter()
            .flatten()
            .all(|value| *value != B::zero()));
        let message = (0..64)
            .map(|i| <B as ShortBaseField>::from_u64(i + 1))
            .collect::<Vec<_>>();
        let mut encoded = vec![B::zero(); code.codeword_len().unwrap()];
        code.encode_base_into(&message, &mut encoded).unwrap();
        assert_eq!(&encoded[..64], message.as_slice());
        assert_eq!(code.query_security_bits(100).unwrap(), 108);
        assert!(
            code.proximity_distance_bound(100)
                .unwrap()
                .log2_failure_probability
                <= -108.0
        );

        let mut identity = vec![B::zero(); 64];
        identity[0] = B::one();
        let unproven =
            ShortQaCode::<B>::from_group_algebra(vec![identity, vec![B::zero(); 64]]).unwrap();
        assert!(unproven.distance_bound(100).is_err());
        assert_eq!(unproven.num_queries(100, 0, 128).unwrap(), 128);
    }

    #[test]
    fn mersenne31_nonzero_sampling_is_systematic_and_rejects_unproven_parameters() {
        check_nonzero_sampling::<Mersenne31>();
    }

    #[test]
    fn goldilocks_nonzero_sampling_is_systematic_and_rejects_unproven_parameters() {
        check_nonzero_sampling::<Goldilocks>();
    }

    fn check_blocked_transform<F: ShortFieldElement>(input: Vec<F>, scale: F) {
        let mut reference = input.clone();
        short_wht_in_place(&mut reference).unwrap();
        for radix in [2, 4, 8] {
            for simd in [false, true] {
                let mut fused = input.clone();
                short_wht_fused_in_place(&mut fused, radix, simd).unwrap();
                assert_eq!(fused, reference, "radix={radix}, simd={simd}");
            }
        }
        let mut actual = input.clone();
        short_wht_blocked_in_place(&mut actual).unwrap();
        assert_eq!(actual, reference);
        short_wht_blocked_in_place(&mut actual).unwrap();
        assert!(actual
            .iter()
            .zip(&input)
            .all(|(left, right)| *left == *right * scale));
    }

    fn check_blocked_wht_fields<B: ShortBaseField>() {
        let mut rng = StdRng::seed_from_u64(0xb10c128);
        for log_len in [0, 1, 6, 11, 12, 13, 14, 15, 16, 17] {
            let len = 1usize << log_len;
            let scale = B::from_u64(len as u64);
            for pattern in 0..4 {
                let base = (0..len)
                    .map(|row| match pattern {
                        0 => B::zero(),
                        1 => -B::one(),
                        2 if row % 2 == 0 => B::one(),
                        2 => -B::one(),
                        _ => B::sample_uniform(&mut rng),
                    })
                    .collect();
                check_blocked_transform(base, scale);
                let extension = (0..len)
                    .map(|row| {
                        B::Extension::from_basis_coefficients_fn(|coefficient| match pattern {
                            0 => B::zero(),
                            1 => -B::one(),
                            2 if (row + coefficient) % 2 == 0 => B::one(),
                            2 => -B::one(),
                            _ => B::sample_uniform(&mut rng),
                        })
                    })
                    .collect();
                check_blocked_transform(extension, B::Extension::from_base(scale));
            }
        }
    }

    #[test]
    fn blocked_wht_preserves_prime65521_base_and_extension() {
        check_blocked_wht_fields::<Prime65521>();
    }

    #[test]
    fn blocked_wht_preserves_mersenne31_base_and_extension() {
        check_blocked_wht_fields::<Mersenne31>();
    }

    #[test]
    fn blocked_wht_preserves_goldilocks_base_and_extension() {
        check_blocked_wht_fields::<Goldilocks>();
    }

    #[test]
    fn blocked_wht_preserves_mersenne127_base_and_extension() {
        check_blocked_wht_fields::<Mersenne127>();
    }

    #[test]
    fn blocked_wht_rejects_invalid_lengths_without_mutation() {
        for len in [0, 3, 4095, 4097] {
            let mut values = vec![Mersenne127::one(); len];
            let original = values.clone();
            assert!(matches!(
                short_wht_blocked_in_place(&mut values),
                Err(Error::EncodingError)
            ));
            assert_eq!(values, original);
        }
    }

    fn check_blocked_encoding<B: ShortBaseField>() {
        let mut rng = StdRng::seed_from_u64(0xb10c129);
        for len in [1, 64, 4096, 8192] {
            for index in [2, 4] {
                // The first coefficient column is deliberately not the identity.
                let columns = (0..index)
                    .map(|block| {
                        (0..len)
                            .map(|row| match (block, row) {
                                (0, 0) => B::from_u64(2),
                                (0, 1) => B::one(),
                                (0, _) => B::zero(),
                                _ => B::sample_uniform(&mut rng),
                            })
                            .collect()
                    })
                    .collect();
                let code = ShortQaCode::<B>::from_group_algebra(columns).unwrap();
                let inverse_len = B::from_u64(len as u64).try_inverse().unwrap();
                assert!(code.alphas()[0].iter().any(|alpha| *alpha != inverse_len));
                let message = (0..len)
                    .map(|_| B::sample_uniform(&mut rng))
                    .collect::<Vec<_>>();
                let extension = (0..len)
                    .map(|_| {
                        B::Extension::from_basis_coefficients_fn(|_| B::sample_uniform(&mut rng))
                    })
                    .collect::<Vec<_>>();
                // Build independent references using the unchanged public WHT.
                // An index-r encoding uses one input WHT and r output WHTs.
                let mut spectrum = message.clone();
                short_wht_in_place(&mut spectrum).unwrap();
                let mut extension_spectrum = extension.clone();
                short_wht_in_place(&mut extension_spectrum).unwrap();
                let mut expected = Vec::with_capacity(len * index);
                let mut extension_expected = Vec::with_capacity(len * index);
                for alpha in code.alphas() {
                    let mut block = spectrum
                        .iter()
                        .zip(alpha)
                        .map(|(value, coefficient)| *value * *coefficient)
                        .collect::<Vec<_>>();
                    short_wht_in_place(&mut block).unwrap();
                    expected.extend(block);
                    let mut block = extension_spectrum
                        .iter()
                        .zip(alpha)
                        .map(|(value, coefficient)| value.mul_base(*coefficient))
                        .collect::<Vec<_>>();
                    short_wht_in_place(&mut block).unwrap();
                    extension_expected.extend(block);
                }
                let mut actual = vec![B::zero(); len * index];
                code.encode_base_into(&message, &mut actual).unwrap();
                assert_eq!(actual, expected);
                let mut extension_actual = vec![B::Extension::zero(); len * index];
                code.encode_extension_into(&extension, &mut extension_actual)
                    .unwrap();
                assert_eq!(extension_actual, extension_expected);
                assert_eq!(
                    code.encode_extension(&extension).unwrap(),
                    extension_expected
                );
                assert_eq!(
                    code.generator_right_projection_extension(&extension)
                        .unwrap(),
                    extension_expected
                );
            }
        }
    }

    #[test]
    fn blocked_wht_encoding_preserves_prime65521_nonsystematic_codes() {
        check_blocked_encoding::<Prime65521>();
    }

    #[test]
    fn systematic_base_encoding_matches_full_wht_mersenne31() {
        type F = Mersenne31;
        let mut rng = StdRng::seed_from_u64(0x51_57_48_54);
        for len in [1, 32, 1 << 13] {
            for index in [2, 4] {
                let code = ShortQaCode::<F>::sample_systematic(len, index, test_seed(37)).unwrap();
                let message: Vec<_> = (0..len).map(|_| F::sample_uniform(&mut rng)).collect();
                let mut spectrum = message.clone();
                short_wht_in_place(&mut spectrum).unwrap();
                let mut expected = Vec::with_capacity(len * index);
                for alpha in code.alphas() {
                    let mut block: Vec<_> = spectrum.iter().zip(alpha)
                        .map(|(value, coefficient)| *value * *coefficient)
                        .collect();
                    short_wht_in_place(&mut block).unwrap();
                    expected.extend(block);
                }
                let mut actual = vec![<F as ShortBaseField>::from_u64(7); len * index];
                code.encode_base_into(&message, &mut actual).unwrap();
                assert_eq!(&actual[..len], &message);
                assert_eq!(actual, expected);

                actual[len..].fill(<F as ShortBaseField>::from_u64(11));
                code.encode_base_in_place(&mut actual).unwrap();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn blocked_wht_encoding_preserves_mersenne31_nonsystematic_codes() {
        check_blocked_encoding::<Mersenne31>();
    }

    #[test]
    fn blocked_wht_encoding_preserves_goldilocks_nonsystematic_codes() {
        check_blocked_encoding::<Goldilocks>();
    }

    #[test]
    fn blocked_wht_encoding_preserves_mersenne127_nonsystematic_codes() {
        check_blocked_encoding::<Mersenne127>();
    }
}
