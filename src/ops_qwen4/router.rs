use crate::dtype::round_f32;
use crate::matrix::RowProjection;
use core::cmp::Ordering;

use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KESTREL_ERR_OUT_OF_MEMORY, KestrelStatus};

use crate::util::try_vec_f32;

use super::WeightRef;

/// Reusable workspace for MoE router logits, softmax, and top-k selection.
pub(crate) struct RouterWorkspace {
    logits: Vec<f32>,
    probabilities: Vec<f32>,
    order: Vec<usize>,
    selected: Vec<(usize, f32)>,
    top_k: usize,
}

impl RouterWorkspace {
    pub(crate) fn new(experts: usize, top_k: usize) -> Result<Self, KestrelStatus> {
        if experts == 0 || top_k == 0 || top_k > experts {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let logits = try_vec_f32(experts)?;
        let probabilities = try_vec_f32(experts)?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(experts)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(top_k)
            .map_err(|_| KESTREL_ERR_OUT_OF_MEMORY)?;
        Ok(Self {
            logits,
            probabilities,
            order,
            selected,
            top_k,
        })
    }

    /// Computes router probabilities for `input_row`, sorts experts by
    /// probability descending with lowest expert id as tie-break, and returns
    /// the top-k `(expert, probability)` pairs.
    pub(crate) fn select_weight(
        &mut self,
        router: &WeightRef<'_>,
        input_row: &[f32],
        norm_topk: bool,
    ) -> Result<&[(usize, f32)], KestrelStatus> {
        let experts = self.logits.len();
        if router.rows != experts || router.cols != input_row.len() {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        for expert in 0..experts {
            let logit = router.dot_row(expert, input_row)?;
            *self.logits.get_mut(expert).ok_or(KESTREL_ERR_INVALID_ARG)? = logit;
        }
        let max_logit = self.logits.iter().fold(f64::NEG_INFINITY, |acc, &value| {
            let value = value as f64;
            if value > acc { value } else { acc }
        });
        let mut sum_exp = 0.0f64;
        for index in 0..experts {
            let logit = *self.logits.get(index).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
            sum_exp += (logit - max_logit).exp();
        }
        for index in 0..experts {
            let logit = *self.logits.get(index).ok_or(KESTREL_ERR_INVALID_ARG)? as f64;
            let probability = (logit - max_logit).exp() / sum_exp;
            *self
                .probabilities
                .get_mut(index)
                .ok_or(KESTREL_ERR_INVALID_ARG)? = round_f32(probability);
        }
        self.order.clear();
        for index in 0..experts {
            self.order.push(index);
        }
        {
            let probabilities = &self.probabilities;
            self.order.sort_by(|&left, &right| {
                let left_prob = probabilities.get(left).copied().unwrap_or(f32::NAN);
                let right_prob = probabilities.get(right).copied().unwrap_or(f32::NAN);
                let ordering = match right_prob.partial_cmp(&left_prob) {
                    Some(ordering) => ordering,
                    None => Ordering::Equal,
                };
                ordering.then_with(|| left.cmp(&right))
            });
        }
        self.selected.clear();
        for &expert in self.order.iter().take(self.top_k) {
            let probability = self
                .probabilities
                .get(expert)
                .copied()
                .ok_or(KESTREL_ERR_INVALID_ARG)?;
            self.selected.push((expert, probability));
        }
        if norm_topk {
            let sum: f64 = self
                .selected
                .iter()
                .map(|&(_, probability)| probability as f64)
                .sum();
            for (_, probability) in &mut self.selected {
                *probability = round_f32((*probability as f64) / sum);
            }
        }
        Ok(&self.selected)
    }
}
