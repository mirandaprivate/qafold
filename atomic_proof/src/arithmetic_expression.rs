use ark_ff::PrimeField;
use std::ops::{Add, Mul, Sub};

#[derive(Clone, Debug, PartialEq)]
pub enum ArithmeticExpression<F: PrimeField> {
    Constant(F),
    PriInput(usize),
    PubInput(usize),
    Add {
        left: Box<ArithmeticExpression<F>>,
        right: Box<ArithmeticExpression<F>>,
    },
    Sub {
        left: Box<ArithmeticExpression<F>>,
        right: Box<ArithmeticExpression<F>>,
    },
    Mul {
        left: Box<ArithmeticExpression<F>>,
        right: Box<ArithmeticExpression<F>>,
    },
    Inv {
        inner: Box<ArithmeticExpression<F>>,
    },
}

#[derive(Clone, Debug)]
pub struct ConstraintSystemBuilder<F: PrimeField> {
    pub num_pub_inputs: usize,
    pub num_pri_inputs: usize,
    pub arithmetic_constraints: Vec<ArithmeticExpression<F>>,
    pub pub_inputs: Vec<F>,
    pub pri_inputs: Vec<F>,
}

impl<F: PrimeField> ConstraintSystemBuilder<F> {
    pub fn new() -> Self {
        Self {
            num_pub_inputs: 0,
            num_pri_inputs: 0,
            arithmetic_constraints: Vec::new(),
            pub_inputs: Vec::new(),
            pri_inputs: Vec::new(),
        }
    }

    pub fn set_inputs(&mut self, pub_inputs: Vec<F>) -> &mut Self {
        self.set_public_inputs(pub_inputs)
    }

    pub fn set_public_inputs(&mut self, pub_inputs: Vec<F>) -> &mut Self {
        self.num_pub_inputs = pub_inputs.len();
        self.pub_inputs = pub_inputs;
        self
    }

    pub fn set_private_inputs(&mut self, pri_inputs: Vec<F>) -> &mut Self {
        self.num_pri_inputs = pri_inputs.len();
        self.pri_inputs = pri_inputs;
        self
    }

    pub fn add_constraint(&mut self, expr: ArithmeticExpression<F>) -> &mut Self {
        self.arithmetic_constraints.push(expr);
        self
    }

    pub fn add_equal_constraint(
        &mut self,
        left: ArithmeticExpression<F>,
        right: ArithmeticExpression<F>,
    ) -> &mut Self {
        self.add_constraint(ArithmeticExpression::sub(left, right))
    }

    pub fn add_equal_vec_constraints(
        &mut self,
        vec_a: Vec<ArithmeticExpression<F>>,
        vec_b: Vec<ArithmeticExpression<F>>,
    ) -> Result<&mut Self, String> {
        if vec_a.len() != vec_b.len() {
            return Err(format!(
                "Vector length mismatch: vec_a has {} elements, vec_b has {} elements",
                vec_a.len(),
                vec_b.len()
            ));
        }

        for (expr_a, expr_b) in vec_a.into_iter().zip(vec_b.into_iter()) {
            self.add_constraint(expr_a - expr_b);
        }
        Ok(self)
    }

    pub fn add_mul_vec_constraint(
        &mut self,
        vec_a: Vec<ArithmeticExpression<F>>,
        vec_b: Vec<ArithmeticExpression<F>>,
        vec_c: Vec<ArithmeticExpression<F>>,
    ) -> Result<&mut Self, String> {
        if vec_a.len() != vec_b.len() || vec_a.len() != vec_c.len() {
            return Err(format!(
                "Vector length mismatch: vec_a has {} elements, vec_b has {} elements, vec_c has {} elements",
                vec_a.len(),
                vec_b.len(),
                vec_c.len()
            ));
        }

        for ((expr_a, expr_b), expr_c) in vec_a
            .into_iter()
            .zip(vec_b.into_iter())
            .zip(vec_c.into_iter())
        {
            self.add_constraint(expr_a * expr_b - expr_c);
        }
        Ok(self)
    }

    pub fn add_inv_vec_constraint(
        &mut self,
        vec_a: Vec<ArithmeticExpression<F>>,
        vec_b: Vec<ArithmeticExpression<F>>,
    ) -> Result<&mut Self, String> {
        if vec_a.len() != vec_b.len() {
            return Err(format!(
                "Vector length mismatch: vec_a has {} elements, vec_b has {} elements",
                vec_a.len(),
                vec_b.len()
            ));
        }

        for (expr_a, expr_b) in vec_a.into_iter().zip(vec_b.into_iter()) {
            self.add_constraint(expr_a * expr_b - ArithmeticExpression::constant(F::one()));
        }
        Ok(self)
    }

    pub fn validate_constraints(&self) -> Result<(), String> {
        for (i, constraint) in self.arithmetic_constraints.iter().enumerate() {
            let value = constraint.evaluate(&self.pub_inputs, &self.pri_inputs)?;
            if value != F::zero() {
                return Err(format!(
                    "Constraint {} violated: expression evaluates to {:?}, expected 0",
                    i, value
                ));
            }
        }
        Ok(())
    }

    pub fn print_summary(&self) {
        println!("=== Constraint System Summary ===");
        println!("Public inputs length: {:?}", self.num_pub_inputs);
        println!("Private inputs length: {:?}", self.num_pri_inputs);
        println!(
            "Arithmetic constraints count: {}",
            self.arithmetic_constraints.len()
        );

        for (i, constraint) in self.arithmetic_constraints.iter().enumerate() {
            println!("Constraint {}: {:?} = 0", i, constraint);
        }
    }
}

impl<F: PrimeField> Default for ConstraintSystemBuilder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: PrimeField> ArithmeticExpression<F> {
    pub fn constant(value: F) -> Self {
        Self::Constant(value)
    }

    pub fn input(index: usize) -> Self {
        Self::PriInput(index)
    }

    pub fn pri_input(index: usize) -> Self {
        Self::PriInput(index)
    }

    pub fn pub_input(index: usize) -> Self {
        Self::PubInput(index)
    }

    pub fn add(left: Self, right: Self) -> Self {
        Self::Add {
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub fn sub(left: Self, right: Self) -> Self {
        Self::Sub {
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub fn mul(left: Self, right: Self) -> Self {
        Self::Mul {
            left: Box::new(left),
            right: Box::new(right),
        }
    }

    pub fn evaluate(&self, pub_inputs: &[F], pri_inputs: &[F]) -> Result<F, String> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::PriInput(index) => pri_inputs
                .get(*index)
                .copied()
                .ok_or_else(|| format!("Private input index {} out of bounds", index)),
            Self::PubInput(index) => pub_inputs
                .get(*index)
                .or_else(|| pri_inputs.get(*index))
                .copied()
                .ok_or_else(|| format!("Public input index {} out of bounds", index)),
            Self::Add { left, right } => {
                Ok(left.evaluate(pub_inputs, pri_inputs)?
                    + right.evaluate(pub_inputs, pri_inputs)?)
            }
            Self::Sub { left, right } => {
                Ok(left.evaluate(pub_inputs, pri_inputs)?
                    - right.evaluate(pub_inputs, pri_inputs)?)
            }
            Self::Mul { left, right } => {
                Ok(left.evaluate(pub_inputs, pri_inputs)?
                    * right.evaluate(pub_inputs, pri_inputs)?)
            }
            Self::Inv { inner } => inner
                .evaluate(pub_inputs, pri_inputs)?
                .inverse()
                .ok_or_else(|| "Cannot compute inverse of zero".to_string()),
        }
    }
}

impl<F: PrimeField> Add for ArithmeticExpression<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::add(self, rhs)
    }
}

impl<F: PrimeField> Sub for ArithmeticExpression<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::sub(self, rhs)
    }
}

impl<F: PrimeField> Mul for ArithmeticExpression<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::mul(self, rhs)
    }
}

pub fn xi_from_challenges_exprs<F: PrimeField>(
    challenges: &[ArithmeticExpression<F>],
) -> Vec<ArithmeticExpression<F>> {
    let mut xi_exprs = vec![ArithmeticExpression::constant(F::one())];

    for challenge in challenges.iter().rev() {
        let left = xi_exprs.clone();
        let right = xi_exprs
            .iter()
            .map(|expr| ArithmeticExpression::mul(expr.clone(), challenge.clone()));
        xi_exprs = left.into_iter().chain(right).collect();
    }

    xi_exprs
}

pub fn xi_ip_from_challenges_exprs<F: PrimeField>(
    challenges_a: &[ArithmeticExpression<F>],
    challenges_b: &[ArithmeticExpression<F>],
) -> ArithmeticExpression<F> {
    challenges_a.iter().zip(challenges_b.iter()).fold(
        ArithmeticExpression::constant(F::one()),
        |acc, (a, b)| {
            ArithmeticExpression::mul(
                acc,
                ArithmeticExpression::add(
                    ArithmeticExpression::constant(F::one()),
                    ArithmeticExpression::mul(a.clone(), b.clone()),
                ),
            )
        },
    )
}

pub fn compute_xi_at_position_expr<F: PrimeField>(
    position: usize,
    cur_log_len: usize,
    challenges: &[ArithmeticExpression<F>],
) -> ArithmeticExpression<F> {
    let cur_len = 1usize << cur_log_len;
    if position % cur_len != 0 {
        return ArithmeticExpression::constant(F::zero());
    }

    let div = position / cur_len;
    let mut expr = ArithmeticExpression::constant(F::one());
    for bit in 0..challenges.len().saturating_sub(cur_log_len) {
        if ((div >> bit) & 1) == 1 {
            let challenge_index = challenges.len() - cur_log_len - 1 - bit;
            expr = ArithmeticExpression::mul(expr, challenges[challenge_index].clone());
        }
    }
    expr
}
