//! Concatenation reduction for equal-shaped matrices.

use ark_crypto_primitives::sponge::Absorb;
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use ark_std::UniformRand;
use fsproof::helper_trans::Transcript;
use mat::utils::matdef::DenseMatFieldCM;
use mat::utils::{linear, xi};

use crate::atomic_protocol::{
    AtomicMatProtocolMultiInput, EvalWithPointMat, MatOp, MultiMatReduction,
};

#[derive(Debug, Clone)]
pub struct Concat<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize>
{
    pub protocol_input: AtomicMatProtocolMultiInput<F>,
}

impl<F: PrimeField + UniformRand + Absorb + CanonicalSerialize + CanonicalDeserialize> Concat<F> {
    pub fn new(hat_c: F, point_c: (Vec<F>, Vec<F>), shape: (usize, usize), num: usize) -> Self {
        if !shape.0.is_power_of_two() || !shape.1.is_power_of_two() {
            panic!("Concat input dimensions must be powers of two");
        }

        let protocol_input = AtomicMatProtocolMultiInput {
            op: MatOp::Concat,
            hat_c,
            point_c,
            shape_inputs: shape,
            num_inputs: num,
            input_mats: Vec::new(),
        };
        Self { protocol_input }
    }

    pub fn set_input(&mut self, input_mats: Vec<DenseMatFieldCM<F>>) {
        self.protocol_input.input_mats = input_mats;
    }

    pub fn clear(&mut self) {
        self.protocol_input.clear();
    }

    pub fn reduce_prover(&mut self, trans: &mut Transcript<F>) -> MultiMatReduction<F> {
        let (point, selectors) = self.derived_point_and_selectors();
        let mut inputs = Vec::with_capacity(self.protocol_input.num_inputs);
        for mat in &self.protocol_input.input_mats {
            let value = mat.proj_lr_challenges(&point.0, &point.1);
            trans.push_response(value);
            inputs.push(EvalWithPointMat {
                value,
                point: point.clone(),
            });
        }
        self.build_reduction(inputs, selectors)
    }

    pub fn verify_as_subprotocol(&mut self, trans: &mut Transcript<F>) -> MultiMatReduction<F> {
        let (point, selectors) = self.derived_point_and_selectors();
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
        self.build_reduction(inputs, selectors)
    }

    fn build_reduction(
        &self,
        inputs: Vec<EvalWithPointMat<F>>,
        selectors: Vec<F>,
    ) -> MultiMatReduction<F> {
        let hats = inputs.iter().map(|input| input.value).collect::<Vec<_>>();
        MultiMatReduction {
            ok: self.protocol_input.hat_c == linear::inner_product(&hats, &selectors),
            inputs,
        }
    }

    fn derived_point_and_selectors(&self) -> ((Vec<F>, Vec<F>), Vec<F>) {
        let input_rows = self.protocol_input.shape_inputs.0;
        let input_cols = self.protocol_input.shape_inputs.1;
        let single_len = input_rows * input_cols;
        let num = self.protocol_input.num_inputs;
        let c_len = (single_len * num).next_power_of_two();
        let log_single_len = single_len.ilog2() as usize;
        let log_c_len = c_len.ilog2() as usize;
        let log_input_rows = input_rows.ilog2() as usize;
        let log_input_cols = input_cols.ilog2() as usize;

        if self.protocol_input.point_c.0.len() != log_c_len
            || !self.protocol_input.point_c.1.is_empty()
        {
            panic!("Concat output point shape is invalid");
        }

        let point_c = &self.protocol_input.point_c.0;
        let point_input = point_c[log_c_len - log_single_len..].to_vec();
        let point_r = point_input[..log_input_cols].to_vec();
        let point_l = point_input[log_input_cols..log_input_cols + log_input_rows].to_vec();
        let selector_point = point_c[..log_c_len - log_single_len].to_vec();
        let selectors = xi::xi_prefix_from_challenges(&selector_point, num);
        ((point_l, point_r), selectors)
    }
}
