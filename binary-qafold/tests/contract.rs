//! Tests at the boundary of the two libraries, independent of benchmark I/O.
use castor::{
    BinaryField, CastorPcs, ChallengeField as F, RsBeepConfig, Transcript,
    binary_qafold::{BinaryQaFold, schedule},
};
use rand::{SeedableRng, rngs::StdRng};

fn tr() -> Transcript {
    Transcript::new(b"compare two authenticated schemes")
}

#[test]
fn reuse_one_actual_commitment_and_open_twice() {
    let (m, r) = (18, 4);
    let top = schedule(m, r, 100).unwrap()[0].params;
    let mut rs = RsBeepConfig {
        log_blowup: 3,
        log_interleave: 3,
        max_final_log_size: 7,
        prelock_points: 2,
        step_tags: 5,
        queries: 1,
        cap_log: 0,
    };
    rs.queries = rs.derive_queries(top.log_cols(), 1, 100).unwrap();
    let castor = CastorPcs::setup(top, rs, &mut StdRng::seed_from_u64(144)).unwrap();
    let (binary, key) = BinaryQaFold::setup(m, r, 100, &mut StdRng::seed_from_u64(144)).unwrap();
    let (wrong, wrong_key) =
        BinaryQaFold::setup(m, r, 100, &mut StdRng::seed_from_u64(145)).unwrap();
    let mut rng = StdRng::seed_from_u64(33);
    let values: Vec<_> = (0..1 << m).map(|_| F::random(&mut rng)).collect();
    let (cm, table) = castor.commit(values.clone()).unwrap();
    assert_eq!(cm, binary.commit(values.clone()).unwrap().0);
    for index in [0b101101usize, (1 << m) - 1] {
        let point: Vec<_> = (0..m)
            .map(|j| if index >> j & 1 == 0 { F::ZERO } else { F::ONE })
            .collect();
        let (y, p, _) = binary.open(&table, &point, &mut tr()).unwrap();
        let (z, base, _) = castor.eval(&table, &point, &mut tr()).unwrap();
        assert_eq!(values[index], y);
        assert_eq!(y, z);
        key.verify(&cm, &point, y, &p, &mut tr()).unwrap();
        castor
            .verifier()
            .verify(&cm, &point, z, &base, &mut tr())
            .unwrap();
        assert!(wrong_key.verify(&cm, &point, y, &p, &mut tr()).is_err());
        assert!(wrong.open(&table, &point, &mut tr()).is_err());
        let mut broken = cm.clone();
        broken.row_tags[0] += F::ONE;
        assert!(key.verify(&broken, &point, y, &p, &mut tr()).is_err());
    }
}

#[test]
fn three_switches_zero_witness() {
    let (m, r) = (19, 2);
    let (binary, key) = BinaryQaFold::setup(m, r, 100, &mut StdRng::seed_from_u64(123)).unwrap();
    let (cm, data, _) = binary.commit(vec![F::ZERO; 1 << m]).unwrap();
    let point = vec![F::ONE; m];
    let (y, p, _) = binary.open(&data, &point, &mut tr()).unwrap();
    assert_eq!(y, F::ZERO);
    assert_eq!(p.depth(), 4);
    key.verify(&cm, &point, y, &p, &mut tr()).unwrap();
    assert!(binary.open(&data, &point[1..], &mut tr()).is_err());
}

#[test]
fn invalid_profiles_are_rejected() {
    for (m, r, bits) in [(5, 4, 100), (5, 0, 100), (31, 5, 100), (24, 4, 128)] {
        assert!(schedule(m, r, bits).is_err());
    }
}
