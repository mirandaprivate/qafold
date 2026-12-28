//! digest 0.10 adapter for the exact BLAKE3 version in the workspace lock.
use digest::{
    consts::U32, FixedOutput, FixedOutputReset, HashMarker, Output, OutputSizeUser, Reset, Update,
};

#[derive(Clone, Debug, Default)]
pub struct Blake3Digest(blake3::Hasher);

impl OutputSizeUser for Blake3Digest {
    type OutputSize = U32;
}
impl HashMarker for Blake3Digest {}
impl Update for Blake3Digest {
    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}
impl Reset for Blake3Digest {
    fn reset(&mut self) {
        self.0.reset();
    }
}
impl FixedOutput for Blake3Digest {
    fn finalize_into(self, out: &mut Output<Self>) {
        out.copy_from_slice(self.0.finalize().as_bytes());
    }
}
impl FixedOutputReset for Blake3Digest {
    fn finalize_into_reset(&mut self, out: &mut Output<Self>) {
        out.copy_from_slice(self.0.finalize().as_bytes());
        self.0.reset();
    }
}
impl zktools::util::hash::Hash for Blake3Digest {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_input_and_reset_match_blake3() {
        let mut state = Blake3Digest::default();
        for n in [0, 32, 64, 1024, 4096, 4097] {
            let input: Vec<_> = (0..n).map(|i| i as u8).collect();
            for block in input.chunks(31) {
                state.update(block);
            }
            let expected = blake3::hash(&input);
            assert_eq!(
                state.clone().finalize_fixed().as_slice(),
                expected.as_bytes()
            );
            assert_eq!(state.finalize_fixed_reset().as_slice(), expected.as_bytes());
        }
    }
}
