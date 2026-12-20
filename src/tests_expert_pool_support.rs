use crate::test_util::sample_values;

pub(crate) struct TestExpert<'a> {
    pub(crate) gate_up: &'a [f32],
    pub(crate) down: &'a [f32],
}

pub(crate) fn model_values(rows: u32, cols: u32, seed: u32) -> Vec<f32> {
    sample_values(rows, cols, seed)
        .into_iter()
        .map(|value| value * 0.25)
        .collect()
}

pub(crate) fn dot64(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum()
}

pub(crate) fn silu64(value: f32) -> f32 {
    let value = value as f64;
    (value / (1.0 + (-value).exp())) as f32
}

pub(crate) fn sigmoid64(value: f32) -> f32 {
    let value = value as f64;
    (1.0 / (1.0 + (-value).exp())) as f32
}

pub(crate) fn reference_expert_output(
    input: &[f32],
    gate_up: &[f32],
    down: &[f32],
    hidden: usize,
    intermediate: usize,
) -> Vec<f32> {
    let mut mid = vec![0.0f32; intermediate];
    for index in 0..intermediate {
        let gate = dot64(&gate_up[index * hidden..(index + 1) * hidden], input) as f32;
        let up_start = (index + intermediate) * hidden;
        let up = dot64(&gate_up[up_start..up_start + hidden], input) as f32;
        mid[index] = silu64(gate) * up;
    }
    let mut out = vec![0.0f32; hidden];
    for output in 0..hidden {
        out[output] = dot64(
            &down[output * intermediate..(output + 1) * intermediate],
            &mid,
        ) as f32;
    }
    out
}

pub(crate) type SharedCachedRef<'a> = (&'a [f32], &'a [f32], Option<&'a [f32]>, usize);

#[allow(
    clippy::too_many_arguments,
    reason = "Keep operation parameters in backend contract order"
)]
pub(crate) fn reference_cached_output(
    hidden_values: &[f32],
    tokens: usize,
    hidden_size: usize,
    intermediate: usize,
    top_k: usize,
    selected_idx: &[u32],
    selected_prob: &[f32],
    expert_slots: &[u32],
    slots: &[Option<TestExpert<'_>>],
    shared: Option<SharedCachedRef<'_>>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * hidden_size];
    for token in 0..tokens {
        let input = &hidden_values[token * hidden_size..(token + 1) * hidden_size];
        let out_row = &mut out[token * hidden_size..(token + 1) * hidden_size];
        for rank in 0..top_k {
            let entry = token * top_k + rank;
            let expert_id = selected_idx[entry] as usize;
            if expert_id >= expert_slots.len() {
                continue;
            }
            let slot = expert_slots[expert_id];
            if slot == u32::MAX {
                continue;
            }
            let Some(Some(expert)) = slots.get(slot as usize) else {
                continue;
            };
            let y = reference_expert_output(
                input,
                expert.gate_up,
                expert.down,
                hidden_size,
                intermediate,
            );
            let probability = selected_prob[entry];
            for output in 0..hidden_size {
                out_row[output] += probability * y[output];
            }
        }
        if let Some((shared_gate_up, shared_down, shared_gate_weight, shared_intermediate)) = shared
        {
            let shared_y = reference_expert_output(
                input,
                shared_gate_up,
                shared_down,
                hidden_size,
                shared_intermediate,
            );
            let scale = match shared_gate_weight {
                Some(gate_weight) => sigmoid64(dot64(&gate_weight[..hidden_size], input) as f32),
                None => 1.0,
            };
            for output in 0..hidden_size {
                out_row[output] += shared_y[output] * scale;
            }
        }
    }
    out
}
