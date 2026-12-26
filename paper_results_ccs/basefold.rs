// Local BaseFold adapter. Keep each digest inline so the tree does not
// require billions of separately allocated byte vectors.
use ark_poly::DenseMultilinearExtension;
use ark_serialize::CanonicalDeserialize;
use poly_commit::{PolynomialCommitment,linear_codes::{BasefoldPCS,BasefoldProof}};
#[derive(Debug,Clone,Default,Eq,PartialEq,Hash,CanonicalSerialize,CanonicalDeserialize)]
struct Node([u8;32]);
impl AsRef<[u8]> for Node { fn as_ref(&self) -> &[u8] { &self.0 } }
impl From<Vec<u8>> for Node {
    fn from(bytes:Vec<u8>) -> Node { Node(bytes.try_into().expect("32-byte digest")) }
}
#[derive(Debug,Clone)]
struct Leaves;
impl CRHScheme for Leaves {
    type Input=Vec<Fr>;
    type Output=Node;
    type Parameters=();
    fn setup<R:RngCore>(_: &mut R) -> Result<(), ark_crypto_primitives::Error> { Ok(()) }
    fn evaluate<T:Borrow<Vec<Fr>>>(_:&(),input:T) -> Result<Node,ark_crypto_primitives::Error> {
        let elements=input.borrow();
        assert_eq!(elements.len(),2);
        let mut bytes=[0u8;32];
        for (e,out) in elements.iter().zip(bytes.chunks_exact_mut(16)) {
            e.serialize_compressed(out)?;
        }
        Ok(Node(Blake2s256::digest(bytes).into()))
    }
}
type BF=BasefoldPCS<Fr,DenseMultilinearExtension<Fr>,Leaves>;
fn main() {
    let mut rng=StdRng::seed_from_u64(0x424153455f435353);
    assert_eq!(rayon::current_num_threads(),32);
    let timer=Instant::now();
    // Both keys returned by trim are exact clones of pp. Borrow one immutable
    // copy of the random setup tables across commitment, proof and verification.
    let pp=BF::setup(30,Some(30),&mut rng).unwrap();
    let setup=timer.elapsed().as_secs_f64();
    assert_eq!((pp.num_vars,pp.log_rate,pp.basecode_rounds,pp.num_rounds,pp.num_verifier_queries,pp.rs_basecode),
               (30,1,6,24,740,true));
    println!("setup_s={setup:.9}");
    let (witness,point,scale)=input_n30(0);
    let eval_start=Instant::now();
    let y=evaluate_row_major_mle(&witness,1<<15,1<<15,&point);
    println!("claim_prepare_s={:.9}",eval_start.elapsed().as_secs_f64());
    report_claim(y,scale);
    let timer=Instant::now();
    let (cm,state)=BF::commit_evaluation_vec(&pp,"f".to_owned(),witness,30).unwrap();
    let c=timer.elapsed().as_secs_f64();
    assert_eq!(cm.commitment().codeword_len,1usize<<31);
    println!("commit_s={c:.9}");
    let timer=Instant::now();
    let proof=BF::open_owned_state(&pp,cm.commitment(),point.clone(),state).unwrap();
    let o=timer.elapsed().as_secs_f64();
    println!("open_s={o:.9}");
    let mut bytes=Vec::new();
    proof.serialize_compressed(&mut bytes).unwrap();
    let mut reader=&bytes[..];
    let proof=BasefoldProof::<Fr,Leaves>::deserialize_compressed(&mut reader).unwrap();
    assert!(reader.is_empty());
    let mut sponge=BenchSponge::default();
    let timer=Instant::now();
    let ok=BF::check(&pp,[&cm],&point,[y],&proof,&mut sponge,None).unwrap();
    let v=timer.elapsed().as_secs_f64();
    assert!(ok);
    println!("BASEFOLD_N30,{setup:.9},{c:.9},{o:.9},{v:.9},{},{},{}",bytes.len(),blake3::hash(&bytes),ok);
}
