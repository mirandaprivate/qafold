//! Single-point TensorPCS from the last upstream tree containing the protocol.
//! The input is a packed Boolean table. No changes to the commit/open/verify code.
use binius_core::{
	challenger::{CanObserve, CanSample},
	fiat_shamir::HasherChallenger,
	poly_commit::{
		tensor_pcs::{find_proof_size_optimal_pcs, Proof as EvalProof},
		PolyCommitScheme,
	},
	transcript::{AdviceWriter, Proof, TranscriptWriter},
};
use binius_field::{
	arch::OptimalUnderlier128b, BinaryField128b as E, BinaryField16b as A, BinaryField1b as F,
	Field, PackedBinaryField128x1b as P, PackedBinaryField1x128b as PE, PackedField,
};
use binius_hal::{make_portable_backend, ComputationBackendExt};
use binius_math::MultilinearExtension;
use groestl_crypto::Groestl256;
use rand::{rngs::StdRng, SeedableRng};
use rayon::prelude::*;
use std::{mem::size_of_val, time::Instant};

fn main() {
	let k = 37usize;
	let pcs = find_proof_size_optimal_pcs::<OptimalUnderlier128b, F, A, A, E>(100, k, 1, 2, false)
		.expect("supported packed TensorPCS parameters");
	assert_eq!(pcs.n_vars(), k);
	let workers = rayon::current_num_threads();
	println!("tensor_params log_m={k} row_log={} column_log={} rate=1/4 bits=100 workers={workers} opening={}",
        pcs.log_rows(),pcs.log_cols(),pcs.proof_size(1));
	if std::env::args().nth(1).as_deref() == Some("config") {
		return;
	}
	assert_eq!(workers, 32);
	let mut evals = vec![P::default(); (1usize << k) / P::WIDTH];
	evals
		.par_chunks_mut((1 << 17) / P::WIDTH)
		.enumerate()
		.for_each(|(i, slice)| {
			let mut rng = StdRng::seed_from_u64(0xB001_0000 + i as u64);
			for elem in slice {
				*elem = P::random(&mut rng);
			}
		});
	let bytes = size_of_val(evals.as_slice());
	assert_eq!(bytes, 1usize << 34);
	let poly = MultilinearExtension::from_values(evals).unwrap();
	let polys = [poly.to_ref()];
	let backend = make_portable_backend();
	let before = Instant::now();
	let (cm, state) = pcs.commit(&polys).unwrap();
	let c = before.elapsed().as_secs_f64();
	let cap = size_of_val(cm.0.as_slice());
	println!("tensor_committed c_s={c} cm_bytes={cap}");
	let transcript = || Proof {
		transcript: TranscriptWriter::<HasherChallenger<Groestl256>>::default(),
		advice: AdviceWriter::default(),
	};
	let mut tx = transcript();
	tx.transcript.observe(cm.clone());
	let point: Vec<E> = tx.transcript.sample_vec(k);
	// Obtain a separate reference evaluation while avoiding a 2^37-entry
	// extension-field query. It is input preparation, outside the PCS timers.
	let start = Instant::now();
	let low = backend.multilinear_query::<PE>(&point[..16]).unwrap();
	let high = backend.multilinear_query::<PE>(&point[16..]).unwrap();
	let y: E = poly
		.evaluate_partial_low(&low)
		.unwrap()
		.evaluate(&high)
		.unwrap();
	let prepare = start.elapsed().as_secs_f64();
	println!("tensor_evaluated claim_prepare_s={prepare}");
	tx.transcript.observe(y);
	let start = Instant::now();
	let proof = pcs
		.prove_evaluation(&mut tx.transcript, &state, &polys, &point, &backend)
		.unwrap();
	let o = start.elapsed().as_secs_f64();
	let bytes_open = size_of_val(proof.mixed_t_prime.evals())
		+ proof
			.vcs_proofs
			.iter()
			.map(|(columns, path)| {
				size_of_val(path.as_slice())
					+ columns
						.iter()
						.map(|column| size_of_val(column.as_slice()))
						.sum::<usize>()
			})
			.sum::<usize>();
	let queries = proof.vcs_proofs.len();
	assert_eq!(proof.n_polys, 1);
	assert_eq!(bytes_open, pcs.proof_size(1));
	let copy = EvalProof::<OptimalUnderlier128b, A, E, _> {
		n_polys: proof.n_polys,
		mixed_t_prime: proof.mixed_t_prime.clone(),
		vcs_proofs: proof.vcs_proofs.clone(),
	};
	let mut rx = tx.into_verifier();
	let start = Instant::now();
	rx.transcript.observe(cm.clone());
	let checked_point: Vec<E> = rx.transcript.sample_vec(k);
	assert_eq!(checked_point, point);
	rx.transcript.observe(y);
	pcs.verify_evaluation(&mut rx.transcript, &cm, &point, proof, &[y], &backend)
		.unwrap();
	rx.finalize().unwrap();
	let v = start.elapsed().as_secs_f64() * 1000.;
	let mut wrong = transcript().into_verifier();
	wrong.transcript.observe(cm.clone());
	let _: Vec<E> = wrong.transcript.sample_vec(k);
	wrong.transcript.observe(y + E::ONE);
	assert!(pcs
		.verify_evaluation(&mut wrong.transcript, &cm, &point, copy, &[y + E::ONE], &backend)
		.is_err());
	println!("TENSOR16,{bytes},{workers},{c:.9},{o:.9},{v:.9},{cap},{bytes_open},{queries},{prepare:.9},true,true");
}
