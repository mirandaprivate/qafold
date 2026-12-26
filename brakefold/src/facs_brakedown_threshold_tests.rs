// Independent compatibility and geometry checks for the FACS base-size threshold.

#[test]
fn facs_brakedown_threshold_preserves_legacy_sparse_codewords() {
    type Code = FacsOptimizedBrakedown<Fr, TestMerkleConfig, IdentityHasher>;
    type Encoder = BrakedownCode<Fr, TestMerkleConfig, IdentityHasher>;

    let log_query = TestPP::num_query(100, 8, 2).next_power_of_two().ilog2() as usize;
    for log in [13usize, 14, 15] {
        // Each comparison starts from the same fresh seed. Earlier small-size
        // sampling must not shift the random stream for a later legacy case.
        let seed = 0x4641_4353_4c45_4741 ^ log as u64;
        let mut current_rng = StdRng::seed_from_u64(seed);
        let mut legacy_rng = StdRng::seed_from_u64(seed);
        let code = Code::sample(log, &mut current_rng).unwrap();
        // This is the constructor formula used before the threshold change.
        let mut legacy = TestPP::new(2 * log - log_query, 12, 4, 8, 2, 100);
        legacy.setup(&mut legacy_rng);
        let current = code.parameters().unwrap();
        assert_eq!(code.message_len(), legacy.matrix_dimensions().1);
        assert_eq!(code.codeword_len().unwrap(), legacy.codeword_len());
        assert_eq!(current.security_param, legacy.security_param);
        assert_eq!(current.log_rs_n, legacy.log_rs_n);
        assert_eq!(current.a_mats.len(), legacy.a_mats.len());
        assert_eq!(current.b_mats.len(), legacy.b_mats.len());
        assert_eq!(
            code.sparse_degrees(),
            Some((legacy.a_mats[&0].degree(), legacy.b_mats[&0].degree()))
        );
        for (new_mats, old_mats) in [
            (&current.a_mats, &legacy.a_mats),
            (&current.b_mats, &legacy.b_mats),
        ] {
            for (level, old) in old_mats {
                let new = &new_mats[level];
                assert_eq!(new.shape(), old.shape());
                assert_eq!(new.degree(), old.degree());
                assert_eq!(new.values.data, old.values.data);
                assert_eq!(new.row_indices_usize, old.row_indices_usize);
                assert_eq!(new.multiplicities, old.multiplicities);
            }
        }
        assert_eq!(current.rfc_diagonals, legacy.rfc_diagonals);
        assert_eq!(current.rfc_distances, legacy.rfc_distances);
        assert_eq!(current_rng.next_u64(), legacy_rng.next_u64());

        let k = code.message_len();
        let mut message = (0..k)
            .map(|i| Fr::from((i as u64 + 3).pow(3)))
            .collect::<Vec<_>>();
        let mut actual = vec![Fr::from(0u64); 2 * k];
        let mut expected = actual.clone();
        for boundary_vector in [false, true] {
            if boundary_vector {
                message.fill(Fr::from(0u64));
                message[0] = Fr::from(7u64);
                message[k - 1] = Fr::from(11u64);
            }
            code.encode_into(&message, &mut actual).unwrap();
            Encoder::encode_from_level_serial_into(&message, &legacy, 0, &mut expected).unwrap();
            assert_eq!(
                actual, expected,
                "legacy codeword changed at log base {log}"
            );
        }
    }
}

#[test]
fn facs_brakedown_threshold_small_sparse_geometry_and_buffer_contract() {
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};

    type Code = FacsOptimizedBrakedown<Fr, TestMerkleConfig, IdentityHasher>;
    type Encoder = BrakedownCode<Fr, TestMerkleConfig, IdentityHasher>;

    for (log, expected_degrees) in [(10usize, (12, 12)), (11, (11, 11)), (12, (11, 11))] {
        let mut rng = StdRng::seed_from_u64(0x4641_4353_534d_414c ^ log as u64);
        let code = Code::sample(log, &mut rng).unwrap();
        let k = 1usize << log;
        let pp = code.parameters().unwrap();
        assert_eq!(code.message_len(), k);
        assert_eq!(code.codeword_len().unwrap(), 2 * k);
        assert_eq!(pp.matrix_dimensions(), (1, k));
        assert_eq!(pp.codeword_len(), 2 * k);
        assert_eq!(pp.security_param, 100);
        assert_eq!(pp.log_rs_n, log - 1);
        assert_eq!(pp.num_query, TestPP::num_query(100, 8, 2).min(2 * k));
        assert_eq!(code.sparse_degrees(), Some(expected_degrees));
        assert_eq!(pp.a_mats.len(), 1);
        assert_eq!(pp.b_mats.len(), 1);
        // Sparse matrices are stored in polynomial order: output by input.
        assert_eq!(pp.a_mats[&0].shape(), (k / 4, k));
        assert_eq!(pp.b_mats[&0].shape(), (k / 2, k / 2));
        assert_eq!(pp.a_mats[&0].nnz(), k * expected_degrees.0);
        assert_eq!(pp.b_mats[&0].nnz(), k / 2 * expected_degrees.1);
        assert_eq!(Encoder::message_len_from_level(pp, 0).unwrap(), k);
        assert_eq!(Encoder::codeword_len_from_level(pp, 0).unwrap(), 2 * k);
        assert_eq!(Encoder::message_len_from_level(pp, 1).unwrap(), k / 4);
        assert_eq!(Encoder::codeword_len_from_level(pp, 1).unwrap(), k / 2);
        assert!(FacsBrakedownBase::new(pp, 2).is_err());

        // Inspect tensor geometry without materializing a k-by-k witness.
        let tensor = TestFacs::new(FacsBrakedownBase::new(pp, 0).unwrap(), 32, 0.0).unwrap();
        let dimensions = tensor.dimensions();
        assert_eq!(dimensions.base_message_len, k);
        assert_eq!(dimensions.base_codeword_len, 2 * k);
        assert_eq!(dimensions.message_len, k * k);
        assert_eq!(dimensions.codeword_len, 4 * k * k);
        assert_eq!(tensor.proximity().base_relative_distance, 1.0 / 16.0);
        assert_eq!(tensor.proximity().tensor_relative_distance, 1.0 / 256.0);

        let message = (0..=k)
            .map(|i| Fr::from((i as u64 + 5).pow(2)))
            .collect::<Vec<_>>();
        let sentinel = Fr::from(917u64);
        let mut word = vec![sentinel; 2 * k];
        for input_len in [k - 1, k + 1] {
            assert!(code.encode_into(&message[..input_len], &mut word).is_err());
            assert!(word.iter().all(|value| *value == sentinel));
        }
        for output_len in [2 * k - 1, 2 * k + 1] {
            let mut wrong_output = vec![sentinel; output_len];
            assert!(code.encode_into(&message[..k], &mut wrong_output).is_err());
            assert!(wrong_output.iter().all(|value| *value == sentinel));
        }
        code.encode_into(&message[..k], &mut word).unwrap();
        assert_eq!(&word[..k], &message[..k]);

        // Canonical vector serialization retains the exact 2k-symbol geometry.
        let symbol_bytes = Fr::from(0u64).compressed_size();
        assert_eq!(symbol_bytes, 16);
        let mut encoded = Vec::new();
        word.serialize_compressed(&mut encoded).unwrap();
        assert_eq!(encoded.len(), 8 + 2 * k * symbol_bytes);
        assert_eq!(
            u64::from_le_bytes(encoded[..8].try_into().unwrap()),
            (2 * k) as u64
        );
        let decoded = Vec::<Fr>::deserialize_compressed(encoded.as_slice()).unwrap();
        assert_eq!(decoded, word);
        assert!(Vec::<Fr>::deserialize_compressed(&encoded[..encoded.len() - 1]).is_err());
    }
}
