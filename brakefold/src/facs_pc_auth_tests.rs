// Authentication-only fixtures use real Merkle paths without setup or encoding.

struct FacsAuthFixture {
    vk: FacsVerifierParameters,
    commitments: Vec<FacsCommitment>,
    claims: Vec<EvalWithPointVec<F>>,
    words: Vec<Vec<F>>,
    trees: Vec<Blake2sMerkleTree>,
}

impl FacsAuthFixture {
    fn new() -> Self {
        let words = (0..6)
            .map(|oracle| {
                (0..1024)
                    .map(|index| F::from((oracle * 100_003 + index * 37 + 11) as u64))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let trees = words
            .iter()
            .map(|word| {
                let leaves = word
                    .chunks(LEAF_SYMBOLS)
                    .map(leaf_digest)
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap();
                Blake2sMerkleTree::from_leaves(leaves).unwrap()
            })
            .collect::<Vec<_>>();
        let commitments = trees
            .iter()
            .map(|tree| FacsCommitment { root: tree.root() })
            .collect::<Vec<_>>();
        let claims = commitments
            .iter()
            .map(|_| EvalWithPointVec {
                point: vec![F::from(3u64); 8],
                value: F::from(0u64),
            })
            .collect();
        let mut vk = FacsVerifierParameters {
            dimensions: FacsTensorDimensions {
                base_message_len: 16,
                base_codeword_len: 32,
                message_len: 256,
                codeword_len: 1024,
            },
            proximity: FacsProximityParameters::new(32, 0.5, 0.25 / 32.0).unwrap(),
            index_roots: Vec::new(),
            setup_digest: [0u8; 32],
            batch_queries: 0,
        };
        vk.setup_digest = verifier_key_digest::<F>(&vk);
        Self {
            vk,
            commitments,
            claims,
            words,
            trees,
        }
    }

    fn query(&self, oracle: usize, index: usize) -> FacsOracleQuery<F> {
        let leaf = index / LEAF_SYMBOLS;
        let start = leaf * LEAF_SYMBOLS;
        FacsOracleQuery {
            values: self.words[oracle][start..start + LEAF_SYMBOLS].to_vec(),
            siblings: self.trees[oracle].path(leaf).unwrap().siblings,
        }
    }

    fn proof(&self, ids: &[usize], row_count: usize) -> (Vec<usize>, FacsReductionProof<F>) {
        let indices = (0..row_count)
            .map(|row| (row * 37 + 11) % self.vk.dimensions.codeword_len)
            .collect::<Vec<_>>();
        let mut queries = [3, 72, 511]
            .iter()
            .map(|index| self.query(ids[0], *index))
            .collect::<Vec<_>>();
        for index in &indices {
            for id in ids {
                queries.push(self.query(*id, *index));
            }
        }
        (
            indices,
            FacsReductionProof {
                queries,
                ..FacsReductionProof::default()
            },
        )
    }

    fn session<'a>(
        &'a self,
        proof: &'a FacsReductionProof<F>,
        first_id: usize,
    ) -> Session<'a, F, VerifierOnlyBase> {
        let mut session = Session::new(
            &self.vk,
            &self.commitments,
            &self.claims,
            Cow::Borrowed(proof),
        )
        .unwrap();
        // A real preceding phase exercises a nonzero proof-slice offset.
        session
            .authenticate_queries(&[first_id], &[3, 72, 511])
            .unwrap();
        for index in [3, 72, 511] {
            assert_eq!(
                session.query(first_id, index, None, true).unwrap(),
                self.words[first_id][index]
            );
        }
        assert_eq!(session.query_cursor, 3);
        assert_eq!(session.authenticated_until, 3);
        session
    }

    fn assert_rejected(&self, proof: &FacsReductionProof<F>, ids: &[usize], indices: &[usize]) {
        let mut session = self.session(proof, ids[0]);
        let transcript = session.transcript.digest();
        assert!(session.authenticate_queries(ids, indices).is_err());
        assert_eq!(session.authenticated_until, 3);
        assert_eq!(session.query_cursor, 3);
        assert_eq!(session.transcript.digest(), transcript);
    }
}

fn facs_auth_in_thread_pools(check: impl Fn(usize) + Sync) {
    #[cfg(feature = "parallel")]
    for threads in [1usize, 4, 64] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| check(threads));
    }
    #[cfg(not(feature = "parallel"))]
    check(1);
}

#[test]
fn facs_authentication_chunks_preserve_query_order_and_tail() {
    let fixture = FacsAuthFixture::new();
    facs_auth_in_thread_pools(|_| {
        // Nonidentity IDs expose row/oracle offset errors at chunk boundaries.
        // Cases also straddle the 256-query parallel threshold.
        for (ids, rows) in [
            (&[4][..], [0, 1, 255, 256, 529]),
            (&[4, 0, 5][..], [0, 1, 85, 86, 263]),
            (&[5, 2, 0, 4, 1, 3][..], [0, 1, 42, 43, 263]),
        ] {
            for row_count in rows {
                let (indices, proof) = fixture.proof(ids, row_count);
                let mut session = fixture.session(&proof, ids[0]);
                let transcript = session.transcript.digest();
                session.authenticate_queries(ids, &indices).unwrap();
                assert_eq!(session.authenticated_until, proof.queries.len());
                assert_eq!(session.query_cursor, 3);
                assert_eq!(session.transcript.digest(), transcript);
                for index in indices {
                    for id in ids {
                        assert_eq!(
                            session.query(*id, index, None, false).unwrap(),
                            fixture.words[*id][index]
                        );
                    }
                }
                assert_eq!(session.query_cursor, proof.queries.len());
            }
        }
    });
}

#[test]
fn facs_authentication_chunks_reject_malformed_boundaries_without_advancing() {
    let fixture = FacsAuthFixture::new();
    facs_auth_in_thread_pools(|threads| {
        for (ids, rows) in [
            (&[4][..], 529),
            (&[4, 0, 5][..], 263),
            (&[5, 2, 0, 4, 1, 3][..], 263),
        ] {
            let (indices, mut proof) = fixture.proof(ids, rows);
            let count = ids.len() * indices.len();
            let chunk_len = count.div_ceil(threads * 4);
            assert_ne!(count % chunk_len, 0, "exercise a partial final chunk");
            let mut positions = vec![0, chunk_len - 1, chunk_len, count - 1];
            positions.sort_unstable();
            positions.dedup();
            for position in positions {
                let offset = 3 + position;
                let original = proof.queries[offset].clone();
                for mutation in 0..6 {
                    let query = &mut proof.queries[offset];
                    match mutation {
                        0 => query.values[0] += F::from(1u64),
                        1 => query.siblings[0][0] ^= 1,
                        2 => {
                            query.values.pop();
                        }
                        3 => query.values.push(F::from(0u64)),
                        4 => {
                            query.siblings.pop();
                        }
                        5 => query.siblings.push([0u8; 32]),
                        _ => unreachable!(),
                    }
                    fixture.assert_rejected(&proof, ids, &indices);
                    proof.queries[offset] = original.clone();
                }
            }
            proof.queries.pop();
            fixture.assert_rejected(&proof, ids, &indices);
        }
    });
}
