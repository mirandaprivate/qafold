//! Linear combination reduction for equal-shaped matrices.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::linear;
use mat::utils::matdef::DenseMatFieldCM;

use crate::atomic_protocol::{
    AtomicMatProtocolMultiInput, EvalWithPointMat, MatOp, MultiMatReduction,
};

#[derive(Debug, Clone)]
pub struct LinComb<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
{
    pub coeff: Vec<F>,
    pub protocol_input: AtomicMatProtocolMultiInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> LinComb<F> {
    pub fn new(
        hat_c: F,
        point_c: (Vec<F>, Vec<F>),
        shape: (usize, usize),
        num: usize,
        coeff: Vec<F>,
    ) -> Self {
        if !shape.0.is_power_of_two() || !shape.1.is_power_of_two() {
            panic!("LinComb input dimensions must be powers of two");
        }
        if coeff.len() != num {
            panic!("LinComb coefficient count must match input count");
        }

        let protocol_input = AtomicMatProtocolMultiInput {
            op: MatOp::LinComb,
            hat_c,
            point_c,
            shape_inputs: shape,
            num_inputs: num,
            input_mats: Vec::new(),
        };
        Self {
            coeff,
            protocol_input,
        }
    }

    pub fn default() -> Self {
        Self::new(F::zero(), (Vec::new(), Vec::new()), (1, 1), 0, Vec::new())
    }

    pub fn set_input(&mut self, input_mats: Vec<DenseMatFieldCM<F>>) {
        self.protocol_input.input_mats = input_mats;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> MultiMatReduction<F> {
        let point = self.protocol_input.point_c.clone();
        self.validate_point();
        let mut inputs = Vec::with_capacity(self.protocol_input.num_inputs);
        for mat in &self.protocol_input.input_mats {
            if mat.shape != self.protocol_input.shape_inputs {
                panic!("LinComb input matrix shape does not match protocol shape");
            }
            let value = mat.proj_lr_challenges(&point.0, &point.1);
            trans.push_response(value);
            inputs.push(EvalWithPointMat {
                value,
                point: point.clone(),
            });
        }
        self.build_reduction(inputs)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> MultiMatReduction<F> {
        let point = self.protocol_input.point_c.clone();
        self.validate_point();
        let inputs = (0..self.protocol_input.num_inputs)
            .map(|_| {
                let value = trans.get_at_position(trans.pointer);
                trans.pointer += 1;
                EvalWithPointMat {
                    value,
                    point: point.clone(),
                }
            })
            .collect();
        self.build_reduction(inputs)
    }

    fn validate_point(&self) {
        if self.protocol_input.point_c.0.len()
            != self.protocol_input.shape_inputs.0.ilog2() as usize
            || self.protocol_input.point_c.1.len()
                != self.protocol_input.shape_inputs.1.ilog2() as usize
        {
            panic!("LinComb point shape does not match matrix shape");
        }
    }

    fn build_reduction(&self, inputs: Vec<EvalWithPointMat<F>>) -> MultiMatReduction<F> {
        let hats = inputs.iter().map(|input| input.value).collect::<Vec<_>>();
        MultiMatReduction {
            ok: linear::inner_product(&hats, &self.coeff) == self.protocol_input.hat_c,
            inputs,
        }
    }
}
