//! Utility functions for the adaptive Fiat-Shamir transformation
//!
use ark_crypto_primitives::sponge::Absorb;
use ark_ff::UniformRand;
use ark_ff::{BigInteger, PrimeField};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::rand::rngs::StdRng;
use ark_std::rand::SeedableRng;
use std::marker::PhantomData;
use zktools::util::hash::{Blake2s256, Hash};

use crate::poseidon::Poseidon;

/// Fiat-Shamir transcript for zero-knowledge proofs
#[derive(Clone, Debug)]
pub struct FiatShamir<F: PrimeField, H: Hash = Blake2s256> {
    pub hasher: H,
    pub initial_state: F,
    pub cur_state: F,
    pub proof_vec: Vec<F>,
    pub state_vec: Vec<F>,
    absorbed_indices: Vec<usize>,
    _marker: PhantomData<H>,
}

/// Serializable structure for FiatShamir using ark-serialize
#[derive(Clone, Debug)]
pub struct FiatShamirSerialized<F: PrimeField> {
    pub initial_state: F,
    pub proof_vec: Vec<F>,
}

// Implementation of FiatShamir
impl<F: PrimeField + UniformRand + Absorb, H: Hash> FiatShamir<F, H> {
    /// Create a new Fiat-Shamir transform
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let mut rng = StdRng::seed_from_u64(42u64);
        let initial_state = F::rand(&mut rng);
        Self::new_with_state(F::zero(), initial_state)
    }

    /// Create a new Fiat-Shamir transform with specific initial state
    pub fn new_with_state(c: F, initial_state: F) -> Result<Self, Box<dyn std::error::Error>> {
        let cur_state = initial_state;

        // Initialize with zero in proof_vec and initial_state in state_vec
        let mut proof_vec = Vec::<F>::new();
        let mut state_vec = Vec::<F>::new();
        proof_vec.push(c);
        state_vec.push(initial_state);

        Ok(Self {
            hasher: Self::hash_state_from_initial_state(initial_state),
            initial_state,
            cur_state,
            proof_vec,
            state_vec,
            absorbed_indices: Vec::new(),
            _marker: PhantomData,
        })
    }

    fn absorb_field(hasher: &mut H, elem: F) {
        hasher.update(&elem.into_bigint().to_bytes_le());
    }

    fn hash_state_from_initial_state(initial_state: F) -> H {
        let mut hasher = H::default();
        Self::absorb_field(&mut hasher, initial_state);
        hasher
    }

    fn squeeze_from_hash(hasher: &mut H) -> F {
        let hash = hasher.finalize_fixed_reset();
        hasher.update(&hash);
        F::from_le_bytes_mod_order(hash.as_ref())
    }

    fn next_state(hasher: &mut H, cur_state: F, tran_elem: F) -> F {
        Self::absorb_field(hasher, tran_elem);
        let poseidon =
            Poseidon::<F>::new_with_recommended_params().expect("Failed to create Poseidon");
        let next_state = poseidon.hash2to1(cur_state, tran_elem);
        Self::absorb_field(hasher, next_state);
        next_state
    }

    fn absorb_next_unabsorbed(&mut self) -> Option<F> {
        if self.proof_vec.is_empty() {
            return None;
        }

        let absorb_index = self.proof_vec.len() - 1;
        if self.absorbed_indices.last() == Some(&absorb_index) {
            return None;
        }

        let new_state = Self::next_state(
            &mut self.hasher,
            self.cur_state,
            self.proof_vec[absorb_index],
        );
        self.cur_state = new_state;
        self.absorbed_indices.push(absorb_index);

        Some(new_state)
    }

    /// Push a transcript element to the transcript without updating the state.
    pub fn push(&mut self, tran_elem: F) {
        self.proof_vec.push(tran_elem);
        self.state_vec.push(self.cur_state);
    }

    /// Generate challenge after absorbing the previous transcript element.
    pub fn gen_challenge(&mut self) -> F {
        self.absorb_next_unabsorbed();
        let mut challenge_hasher = self.hasher.clone();
        let challenge = Self::squeeze_from_hash(&mut challenge_hasher);
        self.push(challenge);

        challenge
    }

    /// Verify the Fiat-Shamir transcript
    pub fn verify_fs(&self) -> bool {
        // Check vector lengths match
        if self.state_vec.len() != self.proof_vec.len() {
            return false;
        }

        // Handle case with only initial elements. proof_vec[0] is the transcript seed.
        if self.proof_vec.len() == 1 {
            return self.state_vec[0] == self.initial_state;
        }

        let mut expected_states = vec![self.initial_state; self.proof_vec.len()];
        let mut hasher = Self::hash_state_from_initial_state(self.initial_state);
        let mut cur_state = self.initial_state;
        for &idx in &self.absorbed_indices {
            if idx >= self.proof_vec.len() {
                return false;
            }
            cur_state = Self::next_state(&mut hasher, cur_state, self.proof_vec[idx]);
            for state in expected_states.iter_mut().skip(idx + 1) {
                *state = cur_state;
            }
        }

        if self.state_vec != expected_states {
            return false;
        }

        // Also verify that the initial state is correct.
        self.state_vec[0] == self.initial_state
    }

    /// Get the current state
    pub fn get_current_state(&self) -> F {
        self.cur_state.clone()
    }

    /// Get the initial state
    pub fn get_initial_state(&self) -> F {
        self.initial_state.clone()
    }

    /// Get proof vector length (excluding the initial zero)
    pub fn proof_len(&self) -> usize {
        if self.proof_vec.len() > 0 {
            self.proof_vec.len() - 1 // Subtract 1 to exclude the initial zero
        } else {
            0
        }
    }

    /// Reset the transcript to initial state
    pub fn reset(&mut self) {
        self.cur_state = self.initial_state;
        self.hasher = Self::hash_state_from_initial_state(self.initial_state);
        self.proof_vec.clear();
        self.state_vec.clear();
        self.absorbed_indices.clear();

        // Re-initialize with zero and initial_state
        self.proof_vec.push(F::zero());
        self.state_vec.push(self.initial_state);
    }

    /// Get the proof vector (for verification)
    pub fn get_proof_vec(&self) -> Vec<F> {
        self.proof_vec[1..].to_vec()
    }

    /// Get the state vector (for verification)
    pub fn get_state_vec(&self) -> Vec<F> {
        self.state_vec[1..].to_vec()
    }

    /// Return the actual hash transitions as (pre_state, absorbed_element, post_state).
    pub fn get_transition_vectors(&self) -> (Vec<F>, Vec<F>, Vec<F>) {
        let mut pre_states = Vec::with_capacity(self.absorbed_indices.len());
        let mut absorbed_elements = Vec::with_capacity(self.absorbed_indices.len());
        let mut post_states = Vec::with_capacity(self.absorbed_indices.len());

        let mut hasher = Self::hash_state_from_initial_state(self.initial_state);
        let mut cur_state = self.initial_state;
        for &idx in &self.absorbed_indices {
            pre_states.push(cur_state);
            absorbed_elements.push(self.proof_vec[idx]);
            cur_state = Self::next_state(&mut hasher, cur_state, self.proof_vec[idx]);
            post_states.push(cur_state);
        }

        (pre_states, absorbed_elements, post_states)
    }

    /// Create a new FiatShamir instance from existing proof and state vectors
    /// Useful for verification scenarios
    pub fn from_vectors(
        initial_state: F,
        proof_vec: Vec<F>,
        state_vec: Vec<F>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if proof_vec.len() != state_vec.len() {
            return Err("Proof vector and state vector must have the same length".into());
        }

        // Verify the vectors start with the correct initial state.
        if proof_vec.is_empty() || state_vec.is_empty() {
            return Err("Proof and state vectors cannot be empty".into());
        }

        if state_vec[0] != initial_state {
            return Err("First element of state_vec must be initial_state".into());
        }

        let mut hasher = Self::hash_state_from_initial_state(initial_state);
        let mut absorbed_indices = Vec::new();
        let mut cur_state = initial_state;
        for idx in 0..proof_vec.len().saturating_sub(1) {
            let mut candidate_hasher = hasher.clone();
            let next_state = Self::next_state(&mut candidate_hasher, cur_state, proof_vec[idx]);
            if state_vec[idx + 1] == next_state {
                hasher = candidate_hasher;
                cur_state = next_state;
                absorbed_indices.push(idx);
            }
        }

        let instance = Self {
            hasher,
            initial_state,
            cur_state,
            proof_vec,
            state_vec,
            absorbed_indices,
            _marker: PhantomData,
        };

        // Verify the transcript is consistent
        if !instance.verify_fs() {
            return Err("Invalid transcript: verification failed".into());
        }

        Ok(instance)
    }

    /// Get a snapshot of the current transcript state
    pub fn get_snapshot(&self) -> (F, Vec<F>, Vec<F>) {
        (
            self.initial_state,
            self.proof_vec.clone(),
            self.state_vec.clone(),
        )
    }

    /// Verify the transcript and return the final state if valid
    pub fn verify_and_get_final_state(&self) -> Option<F> {
        if self.verify_fs() {
            if self.state_vec.len() == 1 {
                Some(self.initial_state)
            } else {
                Some(*self.state_vec.last().unwrap())
            }
        } else {
            None
        }
    }
}

// Serialization helpers using ark-serialize.
impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize, H: Hash>
    FiatShamir<F, H>
{
    /// Serialize the FiatShamir instance to bytes using ark-serialize
    /// Serializes initial_state, proof_vec, and delayed-absorption metadata.
    pub fn serialize(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut bytes = Vec::new();

        // Serialize initial_state
        self.initial_state.serialize_compressed(&mut bytes)?;

        // Serialize proof_vec length
        (self.proof_vec.len() as u64).serialize_compressed(&mut bytes)?;

        // Serialize each element in proof_vec
        for elem in &self.proof_vec {
            elem.serialize_compressed(&mut bytes)?;
        }

        (self.absorbed_indices.len() as u64).serialize_compressed(&mut bytes)?;
        for index in &self.absorbed_indices {
            (*index as u64).serialize_compressed(&mut bytes)?;
        }

        Ok(bytes)
    }

    /// Deserialize bytes to create a FiatShamir instance using ark-serialize
    /// Reconstructs state_vec by re-hashing the proof_vec
    pub fn deserialize(bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut cursor = std::io::Cursor::new(bytes);

        // Deserialize initial_state
        let initial_state = F::deserialize_compressed(&mut cursor)?;

        // Deserialize proof_vec length
        let proof_len = u64::deserialize_compressed(&mut cursor)? as usize;

        // Deserialize proof_vec
        let mut proof_vec = Vec::with_capacity(proof_len);
        for _ in 0..proof_len {
            let elem = F::deserialize_compressed(&mut cursor)?;
            proof_vec.push(elem);
        }

        // Reconstruct state_vec
        if proof_vec.is_empty() {
            // This should not happen in normal operation, but handle gracefully
            return Err("Deserialized proof_vec cannot be empty".into());
        }

        let absorbed_indices = if (cursor.position() as usize) < bytes.len() {
            let absorbed_len = u64::deserialize_compressed(&mut cursor)? as usize;
            let mut indices = Vec::with_capacity(absorbed_len);
            for _ in 0..absorbed_len {
                let index = u64::deserialize_compressed(&mut cursor)? as usize;
                if index >= proof_vec.len() {
                    return Err("Absorbed index out of bounds".into());
                }
                indices.push(index);
            }
            indices
        } else {
            proof_vec
                .len()
                .checked_sub(1)
                .map(|len| (0..len).collect::<Vec<_>>())
                .unwrap_or_default()
        };

        let mut state_vec = vec![initial_state; proof_vec.len()];
        let mut hasher = Self::hash_state_from_initial_state(initial_state);
        let mut cur_state = initial_state;

        for &i in &absorbed_indices {
            cur_state = Self::next_state(&mut hasher, cur_state, proof_vec[i]);
            for state in state_vec.iter_mut().skip(i + 1) {
                *state = cur_state;
            }
        }

        Ok(Self {
            hasher,
            initial_state,
            cur_state,
            proof_vec,
            state_vec,
            absorbed_indices,
            _marker: PhantomData,
        })
    }

    /// Convert to hex string for easier debugging and storage
    pub fn to_hex(&self) -> Result<String, Box<dyn std::error::Error>> {
        let bytes = self.serialize()?;
        Ok(hex::encode(bytes))
    }

    /// Create from hex string
    pub fn from_hex(hex_str: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = hex::decode(hex_str)?;
        Self::deserialize(&bytes)
    }

    /// Convert to JSON string (simplified version using hex encoding)
    pub fn to_json(&self) -> Result<String, Box<dyn std::error::Error>> {
        let hex_string = self.to_hex()?;
        let json = format!(r#"{{"fiat_shamir_data":"{}"}}"#, hex_string);
        Ok(json)
    }

    /// Create from JSON string
    pub fn from_json(json_str: &str) -> Result<Self, Box<dyn std::error::Error>> {
        // Simple JSON parsing - look for the hex data between quotes
        let start_marker = r#""fiat_shamir_data":""#;
        let start_pos =
            json_str.find(start_marker).ok_or("Invalid JSON format")? + start_marker.len();

        let remaining = &json_str[start_pos..];
        let end_pos = remaining.find('"').ok_or("Invalid JSON format")?;

        let hex_data = &remaining[..end_pos];
        Self::from_hex(hex_data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bls12_381::Fr as BlsFr;
    use ark_ff::Zero;

    #[test]
    fn test_fiat_shamir_creation() {
        println!("=== Testing Fiat-Shamir Creation ===");

        let fs = FiatShamir::<BlsFr>::new().expect("Failed to create Fiat-Shamir instance");

        println!("Initial state: {:?}", fs.get_initial_state());
        println!("Current state: {:?}", fs.get_current_state());
        println!("Proof length: {}", fs.proof_len());
        println!("Actual proof_vec length: {}", fs.proof_vec.len());
        println!("Actual state_vec length: {}", fs.state_vec.len());

        assert_eq!(fs.get_initial_state(), fs.get_current_state());
        assert_eq!(fs.proof_len(), 0); // Excludes initial zero
        assert_eq!(fs.proof_vec.len(), 1); // Includes initial zero
        assert_eq!(fs.state_vec.len(), 1); // Includes initial state
        assert_eq!(fs.proof_vec[0], BlsFr::zero());
        assert_eq!(fs.state_vec[0], fs.initial_state);

        println!("[ok] Fiat-Shamir creation test passed!");
    }

    #[test]
    fn test_fiat_shamir_creation_with_state() {
        println!("=== Testing Fiat-Shamir Creation with State ===");

        let initial_state = BlsFr::from(12345u64);
        let fs = FiatShamir::<BlsFr>::new_with_state(initial_state, initial_state)
            .expect("Failed to create Fiat-Shamir instance with state");

        assert_eq!(fs.get_initial_state(), initial_state);
        assert_eq!(fs.get_current_state(), initial_state);
        assert_eq!(fs.proof_len(), 0);
        assert_eq!(fs.proof_vec.len(), 1);
        assert_eq!(fs.state_vec.len(), 1);
        assert_eq!(fs.proof_vec[0], initial_state);
        assert_eq!(fs.state_vec[0], initial_state);

        println!("[ok] Fiat-Shamir creation with state test passed!");
    }

    #[test]
    fn test_fiat_shamir_push() {
        println!("=== Testing Fiat-Shamir Push ===");

        let mut fs = FiatShamir::<BlsFr>::new_with_state(BlsFr::from(100u64), BlsFr::from(100u64))
            .expect("Failed to create Fiat-Shamir instance");

        let initial_state = fs.get_current_state();
        println!("Initial state: {:?}", initial_state);

        // Push some elements
        let elem1 = BlsFr::from(200u64);
        let elem2 = BlsFr::from(300u64);
        let elem3 = BlsFr::from(400u64);

        println!("Pushing element 1: {:?}", elem1);
        fs.push(elem1);
        let state1 = fs.get_current_state();
        println!("State after push 1: {:?}", state1);

        println!("Pushing element 2: {:?}", elem2);
        fs.push(elem2);
        let state2 = fs.get_current_state();
        println!("State after push 2: {:?}", state2);

        println!("Pushing element 3: {:?}", elem3);
        fs.push(elem3);
        let state3 = fs.get_current_state();
        println!("State after push 3: {:?}", state3);

        // Pushing transcript elements should not update the Fiat-Shamir state.
        assert_eq!(initial_state, state1);
        assert_eq!(state1, state2);
        assert_eq!(state2, state3);

        // Verify proof length (excludes initial zero)
        assert_eq!(fs.proof_len(), 3);
        assert_eq!(fs.proof_vec.len(), 4); // Includes initial zero
        assert_eq!(fs.state_vec.len(), 4); // Includes initial state

        // Verify proof_vec contains the correct elements
        assert_eq!(fs.proof_vec[0], BlsFr::from(100u64));
        assert_eq!(fs.proof_vec[1], elem1);
        assert_eq!(fs.proof_vec[2], elem2);
        assert_eq!(fs.proof_vec[3], elem3);

        // Verify state_vec stays at the current state until a challenge is generated.
        assert_eq!(fs.state_vec[0], initial_state);
        assert_eq!(fs.state_vec[1], initial_state);
        assert_eq!(fs.state_vec[2], initial_state);
        assert_eq!(fs.state_vec[3], initial_state);

        println!("Final proof length: {}", fs.proof_len());
        println!("[ok] Fiat-Shamir push test passed!");
    }

    #[test]
    fn test_fiat_shamir_challenge_generation() {
        println!("=== Testing Fiat-Shamir Challenge Generation ===");

        let mut fs = FiatShamir::<BlsFr>::new_with_state(BlsFr::from(500u64), BlsFr::from(500u64))
            .expect("Failed to create Fiat-Shamir instance");

        let initial_state = fs.get_current_state();
        println!("Initial state: {:?}", initial_state);

        // Generate first challenge
        let challenge1 = fs.gen_challenge();
        println!("Challenge 1: {:?}", challenge1);

        assert_ne!(challenge1, BlsFr::zero());

        // Generate second challenge
        let challenge2 = fs.gen_challenge();
        println!("Challenge 2: {:?}", challenge2);

        // Challenges should be different
        assert_ne!(challenge1, challenge2);

        // Generate third challenge
        let challenge3 = fs.gen_challenge();
        println!("Challenge 3: {:?}", challenge3);
        assert_ne!(challenge2, challenge3);

        assert_eq!(fs.proof_len(), 3);

        // Verify that challenges were properly added to proof_vec
        assert_eq!(fs.proof_vec[1], challenge1);
        assert_eq!(fs.proof_vec[2], challenge2);
        assert_eq!(fs.proof_vec[3], challenge3);

        println!("[ok] Fiat-Shamir challenge generation test passed!");
    }

    #[test]
    fn test_fiat_shamir_verification() {
        println!("=== Testing Fiat-Shamir Verification ===");

        let mut fs =
            FiatShamir::<BlsFr>::new_with_state(BlsFr::from(1000u64), BlsFr::from(1000u64))
                .expect("Failed to create Fiat-Shamir instance");

        // Initial transcript should pass verification
        println!("Initial transcript verification: {}", fs.verify_fs());
        assert!(
            fs.verify_fs(),
            "Initial transcript should pass verification"
        );

        // Add some elements and challenges
        let elem1 = BlsFr::from(2000u64);
        let elem2 = BlsFr::from(3000u64);

        println!("Adding element 1: {:?}", elem1);
        fs.push(elem1);

        println!("Generating challenge 1");
        let _challenge1 = fs.gen_challenge();

        println!("Adding element 2: {:?}", elem2);
        fs.push(elem2);

        println!("Generating challenge 2");
        let _challenge2 = fs.gen_challenge();

        println!("Proof length: {}", fs.proof_len());

        // Now verification should still pass
        let verification_result = fs.verify_fs();
        println!("Verification result: {}", verification_result);
        assert!(
            verification_result,
            "Valid transcript should pass verification"
        );

        println!("[ok] Fiat-Shamir verification test passed!");
    }

    #[test]
    fn test_fiat_shamir_reset() {
        println!("=== Testing Fiat-Shamir Reset ===");

        let mut fs =
            FiatShamir::<BlsFr>::new_with_state(BlsFr::from(9999u64), BlsFr::from(9999u64))
                .expect("Failed to create Fiat-Shamir instance");

        let initial_state = fs.get_initial_state();

        // Add some elements
        fs.push(BlsFr::from(100u64));
        fs.push(BlsFr::from(200u64));
        let _challenge = fs.gen_challenge();

        // Verify state is not initial
        assert_ne!(fs.get_current_state(), initial_state);
        assert_eq!(fs.proof_len(), 3); // 2 pushes + 1 challenge

        // Reset and verify
        fs.reset();
        assert_eq!(fs.get_current_state(), initial_state);
        assert_eq!(fs.proof_len(), 0);
        assert_eq!(fs.proof_vec.len(), 1); // Should have initial zero
        assert_eq!(fs.state_vec.len(), 1); // Should have initial state
        assert_eq!(fs.proof_vec[0], BlsFr::zero());
        assert_eq!(fs.state_vec[0], initial_state);
        assert!(fs.verify_fs());

        println!("[ok] Reset test passed!");
    }

    #[test]
    fn test_fiat_shamir_from_vectors_validation() {
        println!("=== Testing from_vectors Validation ===");

        let initial_state = BlsFr::from(7777u64);

        // Test valid vectors with only initial elements
        let valid_fs = FiatShamir::<BlsFr>::from_vectors(
            initial_state,
            vec![BlsFr::zero()],
            vec![initial_state],
        )
        .expect("Failed to create from valid vectors");

        assert_eq!(valid_fs.get_current_state(), initial_state);
        assert_eq!(valid_fs.proof_len(), 0);
        assert!(valid_fs.verify_fs());

        // Non-zero transcript seeds are valid.
        let result = FiatShamir::<BlsFr>::from_vectors(
            initial_state,
            vec![BlsFr::from(123u64)],
            vec![initial_state],
        );
        assert!(
            result.is_ok(),
            "Non-zero first element in proof_vec should be accepted as seed"
        );

        // Test invalid first element in state_vec
        let result = FiatShamir::<BlsFr>::from_vectors(
            initial_state,
            vec![BlsFr::zero()],
            vec![BlsFr::from(999u64)], // Wrong first element
        );
        assert!(
            result.is_err(),
            "Wrong first element in state_vec should fail"
        );

        // Test empty vectors
        let result = FiatShamir::<BlsFr>::from_vectors(initial_state, vec![], vec![]);
        assert!(result.is_err(), "Empty vectors should fail");

        println!("[ok] from_vectors validation test passed!");
    }
}
