use ark_ff::PrimeField;
use mat::utils::matdef::DenseMatFieldCM;

#[derive(Debug, Clone, PartialEq)]
pub enum MatOp {
    Input,
    Eq,
    EqZero,
    Add,
    Concat,
    Hadamard,
    LinComb,
    Mul,
    Activation,
    Sub,
    InnerProduct,
    WithinRange,
}

#[derive(Debug, Clone)]
pub struct AtomicMatProtocolInput<F: PrimeField> {
    pub op: MatOp,
    pub hat_c: F,
    pub point_c: (Vec<F>, Vec<F>),
    pub a: DenseMatFieldCM<F>,
    pub b: DenseMatFieldCM<F>,
    pub shape_a: (usize, usize),
    pub shape_b: (usize, usize),
    pub shape_c: (usize, usize),
}

#[derive(Debug, Clone)]
pub struct AtomicMatProtocolMultiInput<F: PrimeField> {
    pub op: MatOp,
    pub hat_c: F,
    pub point_c: (Vec<F>, Vec<F>),
    pub shape_inputs: (usize, usize),
    pub num_inputs: usize,
    pub input_mats: Vec<DenseMatFieldCM<F>>,
}

impl<F: PrimeField> AtomicMatProtocolInput<F> {
    pub fn clear(&mut self) {
        self.a = DenseMatFieldCM::new(0, 0);
        self.b = DenseMatFieldCM::new(0, 0);
    }
}

impl<F: PrimeField> AtomicMatProtocolMultiInput<F> {
    pub fn clear(&mut self) {
        self.input_mats = Vec::new();
    }
}

#[derive(Debug, Clone)]
pub struct EvalWithPointMat<F: PrimeField> {
    pub value: F,
    pub point: (Vec<F>, Vec<F>),
}

#[derive(Debug, Clone)]
pub struct EvalWithPointVec<F: PrimeField> {
    pub value: F,
    pub point: Vec<F>,
}

#[derive(Debug, Clone)]
pub struct BinaryMatReduction<F: PrimeField> {
    pub ok: bool,
    pub a: EvalWithPointMat<F>,
    pub b: EvalWithPointMat<F>,
}

#[derive(Debug, Clone)]
pub struct SingleMatReduction<F: PrimeField> {
    pub ok: bool,
    pub a: EvalWithPointMat<F>,
}

#[derive(Debug, Clone)]
pub struct MultiMatReduction<F: PrimeField> {
    pub ok: bool,
    pub inputs: Vec<EvalWithPointMat<F>>,
}

#[derive(Debug, Clone)]
pub struct BinaryVecReduction<F: PrimeField> {
    pub ok: bool,
    pub a: EvalWithPointVec<F>,
    pub b: EvalWithPointVec<F>,
    pub challenges: Vec<F>,
    pub responses: Vec<F>,
}
