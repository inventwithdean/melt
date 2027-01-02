use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{Bool, DType, Device, IndexingUpdateOp, Int, activation::relu, ops::PadMode, s},
};

use crate::qwen4_moe::config;

#[derive(Module, Debug)]
struct Qwen4MoeTextRotaryEmbedding {
    inv_freq: Tensor<1>,
    mrope_section: [usize; 3],
}

impl Qwen4MoeTextRotaryEmbedding {
    fn forward(&self, position_ids: Tensor<2, Int>) -> (Tensor<3>, Tensor<3>) {
        // position_ids: (batch_size, seq_len)\

        let [batch_size, seq_len] = position_ids.dims();
        let position_ids = position_ids
            .unsqueeze_dim::<3>(0)
            .expand([3, batch_size, seq_len]);

        let freqs: Tensor<4> = position_ids.unsqueeze_dim(3).float()
            * self.inv_freq.clone().unsqueeze_dims(&[0, 1, 2]); // (3, batch_size, seq_len, 1) * (1, 1, 1, dim / 2)
        let cos = freqs.clone().cos();
        let sin = freqs.sin();

        let cos = self.recomposition_frequencies(cos);
        let sin = self.recomposition_frequencies(sin);
        (cos, sin)
    }

    fn recomposition_frequencies(&self, freq: Tensor<4>) -> Tensor<3> {
        // freq: (3, batch_size, seq_len, dim / 2)
        let mut freqs_thw = freq.clone().slice(s![0, .., .., ..]).squeeze_dim::<3>(0); // (batch_size, seq_len, dim / 2)
        // runs for 1 and 2
        for dim in 1..3 {
            let offset = dim;
            let length = self.mrope_section[dim] * 3;
            freqs_thw = freqs_thw.slice_assign(
                s![.., .., offset..length;3],
                freq.clone()
                    .slice(s![dim, .., ..,  offset..length;3])
                    .squeeze_dim(0),
            );
        }
        Tensor::cat(vec![freqs_thw.clone(), freqs_thw], 2)
    }
}

#[derive(Config, Debug)]
struct Qwen4MoeTextRotaryEmbeddingConfig {}

impl Qwen4MoeTextRotaryEmbeddingConfig {
    fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextRotaryEmbedding {
        let _ = &config.rope_parameters.rope_type; // default for this model
        let inv_freq = self.compute_default_rope_parameters(config, device);
        let mrope_section = config.rope_parameters.mrope_section;
        Qwen4MoeTextRotaryEmbedding {
            inv_freq,
            mrope_section,
        }
    }

    fn compute_default_rope_parameters(
        &self,
        config: &config::TextConfig,
        device: &Device,
    ) -> Tensor<1> {
        let base = config.rope_parameters.rope_theta;
        let partial_rotary_factor = config.rope_parameters.partial_rotary_factor;
        let head_dim = config.head_dim;
        let dim = (head_dim as f32 * partial_rotary_factor) as usize;

        let base = Tensor::<1>::from_data([base as f32], device);
        let exponent = Tensor::arange_step(0..dim, 2, device).float() / dim as f32;
        // (dim / 2)
        base.powf(exponent).recip() // (1/base^exponent)
    }
}

fn select_topk_indices(scores: Tensor<3>, budget: usize, deterministic: bool) -> Tensor<3, Int> {
    // relevance score of each query against each compressed key group
    // invalid/future/incomplete groups are already filled with -inf
    // scores: (batch_size, seq_len, key_group)

    let [batch_size, seq_len, key_group] = scores.dims();
    let k = budget.min(key_group);

    if k == 0 {
        return Tensor::zeros([batch_size, seq_len, 0], &scores.device());
    }
    let (top_scores, indices) = if deterministic {
        // The sort is unstable, but this function is called with deterministic = false anyway,
        // so we're good
        let (top_scores, indices) = scores.sort_descending_with_indices(2);
        (
            top_scores.slice(s![.., .., ..k]),
            indices.slice(s![.., .., ..k]),
        )
    } else {
        scores.topk_with_indices(k, 2)
    };
    indices.mask_fill(top_scores.equal_scalar(f32::NEG_INFINITY), -1)
}

fn select_compression_indices(
    scores: Tensor<3>,
    cumulative_mask: Tensor<2, Int>,
    budget: usize,
    group_size: usize,
    include_tail: bool,
) -> Tensor<3, Int> {
    // scores: (batch_size, seq_len, key_group)
    // cumulative count of valid tokens, with one extra 0 at the very beginning
    // cumulative_mask: (batch_size, kv_len + 1)

    // e.g. tokens: [PAD, A, B, C, PAD, D, E]
    // cumulative_mask: [0, 0, 1, 2, 3, 3, 4, 5]
    // complete groups: [AB, CD]

    let [batch_size, seq_len, key_group] = scores.dims();

    let counts: Tensor<3, Int> = cumulative_mask
        .clone()
        .slice(s![.., -(seq_len as isize + 1)..])
        .unsqueeze_dim(2); // (batch_size, seq_len + 1, 1)

    // 0 = PAD, 1 = valid token, >1 = start of a new prompt (multiple prompts packed in one row)
    // [0, 1, 2, 3, 3, 4, 5] - [0, 0, 1, 2, 3, 3, 4]
    // -> [0, 1, 1, 1, 0, 1, 1]
    // (batch_size, seq_len, 1)
    let increments = counts.clone().slice(s![.., 1.., ..]) - counts.clone().slice(s![.., ..-1, ..]);

    // number of valid tokens that exist upto current token
    // [0, 1, 2, 3, 3, 4, 5] masked fill becomes
    // [0, 1, 2, 3, 0, 4, 5]
    // (batch_size, seq_len, 1)
    let query_counts = counts
        .slice(s![.., 1.., ..])
        .mask_fill(increments.clone().equal_scalar(0), 0);

    // Only for packed sequences
    let sequence_starts = (query_counts.clone() - 1)
        .mask_fill(increments.lower_equal_scalar(1), 0)
        .cummax(1); // (batch_size, seq_len, 1)
    let first_group = sequence_starts / group_size as i64;

    let complete_groups = query_counts.clone() / group_size as i64;

    let device = &scores.device();
    let candidates: Tensor<3, Int> = Tensor::arange(0..key_group, device).unsqueeze_dims(&[0, 1]); // (1, 1, key_group)
    let invalid = (candidates.clone().lower(first_group))
        | (candidates.greater_equal(complete_groups.clone()));
    let scores = scores.mask_fill(invalid, f32::NEG_INFINITY);

    let group_budget = budget / group_size;
    let groups = select_topk_indices(scores, group_budget, false); // (batch_size, seq_len, k)

    let offsets = Tensor::arange(0..group_size, device);
    let indices = groups.unsqueeze_dim::<4>(3) * group_size as i64
        + offsets.clone().unsqueeze_dims(&[0, 1, 2]); // (batch_size, seq_len, k, group_size)
    let k = indices.dims()[2];
    // (batch_size, seq_len, k * group_size)
    let mut indices = indices
        .reshape([batch_size, seq_len, k * group_size])
        .clamp_min(-1);

    if indices.dims()[2] < budget {
        // (batch_size, seq_len, budget)
        indices = indices.pad([(0, budget - k * group_size)], PadMode::Constant(-1.0))
    }

    if include_tail {
        let tail =
            complete_groups * group_size as i64 + offsets.slice(s![..-1]).unsqueeze_dims(&[0, 1]);
        // (batch_size, seq_len, budget + group_size - 1)
        indices = Tensor::cat(
            vec![
                indices,
                tail.clone().mask_fill(tail.greater_equal(query_counts), -1),
            ],
            2,
        );
    }

    let n_indices = indices.dims()[2];
    let flat_indices = indices.reshape([batch_size, seq_len * n_indices, 1]);
    let mask_expanded: Tensor<3, Int> = cumulative_mask.clone().unsqueeze_dim(1); // (batch_size, 1, kv_len + 1)

    let physical = mask_expanded
        .lower_equal(flat_indices) // (batch_size, seq_len * n_indices, kv_len + 1)
        .int()
        .sum_dim(2) // (batch_size, seq_len * n_indices, 1)
        .reshape([batch_size, seq_len, n_indices]);

    let prefix_offset: Tensor<3, Int> = cumulative_mask.slice(s![0, 0]).unsqueeze_dim(0); // (1, 1, 1)
    physical - 1 + prefix_offset
}

#[derive(Module, Debug)]
struct Qwen4MoeTextIndexerSelector {
    index_head_dim: usize,
    token_budget: usize,
    compress_ratio: usize,
}

impl Qwen4MoeTextIndexerSelector {
    fn forward(
        &self,
        q: Tensor<4>,
        k: Tensor<3>,
        attention_mask: Tensor<2, Int>,
    ) -> Tensor<3, Int> {
        // q: (batch_size, seq_len, index_n_heads, index_head_dim)
        // k: (batch_size, key_group, index_head_dim)
        // attention_mask: (batch_size, kv_len + 1)
        let k: Tensor<4> = k.cast(DType::F32).unsqueeze_dim(1).transpose(); // (batch_size, 1, index_head_dim, key_group)
        // (batch_size, seq_len, index_n_heads, index_head_dim) @ (batch_size, 1, index_head_dim, key_group)
        // -> (batch_size, seq_len, index_n_heads, key_group)
        let scores = q.cast(DType::F32).matmul(k);
        // (batch_size, seq_len, key_group)
        let scores = relu(scores).sum_dim(2).squeeze_dim(2) / (self.index_head_dim as f32).sqrt();

        select_compression_indices(
            scores,
            attention_mask,
            self.token_budget,
            self.compress_ratio,
            true,
        )
    }
}

#[derive(Config, Debug)]
struct Qwen4MoeTextIndexerSelectorConfig {}

impl Qwen4MoeTextIndexerSelectorConfig {
    fn init(&self, config: &config::TextConfig) -> Qwen4MoeTextIndexerSelector {
        let index_head_dim = config.indexer_head_dim;
        let token_budget = config.indexer_budget;
        let compress_ratio = config.indexer_compress_ratio;
        Qwen4MoeTextIndexerSelector {
            index_head_dim,
            token_budget,
            compress_ratio,
        }
    }
}

fn prepare_compression_groups(
    states: Tensor<3>,
    attention_mask: Tensor<2, Int>,
    group_size: usize,
    tail: Option<Tensor<3>>,
) -> (Tensor<4>, Tensor<3>) {
    // states: (batch_size, seq_len, index_head_dim + 2 * rope_dim)
    let [batch_size, seq_len, dim] = states.dims();
    let device = &states.device();

    let candidate_length = seq_len;
    let num_candidates = (candidate_length + group_size - 1) / group_size;

    let counts = attention_mask.slice(s![.., -(seq_len as isize + 1)..]);
    let past_groups = counts.clone().slice(s![.., ..1]) / group_size as i64;
    let new_groups = counts.clone().slice(s![.., -1..]) / group_size as i64 - past_groups.clone();

    let window = if let Some(tail) = tail {
        tail.pad(
            [(0, num_candidates * group_size), (0, 0)],
            PadMode::Constant(0.0),
        )
    } else {
        Tensor::zeros([batch_size, (num_candidates + 1) * group_size, dim], device)
    };

    let slots =
        (counts.clone().slice(s![.., 1..]) - 1 - past_groups * group_size as i64).clamp_min(0);
    let valid = counts.clone().slice(s![.., 1..]) - counts.slice(s![.., ..-1]);
    let valid = valid.greater_scalar(0);

    let indices = slots
        .unsqueeze_dim::<3>(2)
        .expand([batch_size, seq_len, dim]);
    let valid = valid.bool_not().unsqueeze_dim::<3>(2);
    let states = states.mask_fill(valid, 0.0);

    // (batch_size, (num_candidates + 1) * group_size, dim)
    let window = window.scatter(1, indices, states, IndexingUpdateOp::Add);

    let groups = window.reshape([batch_size, num_candidates + 1, group_size, dim]);

    let new_groups = new_groups
        .unsqueeze_dims::<4>(&[2, 3]) // (batch_size, 1, 1, 1)
        .expand([batch_size, 1, group_size, dim]);

    let tail = groups.clone().gather(1, new_groups).squeeze_dim::<3>(1); // (batch_size, group_size, dim)

    let groups = groups.slice(s![.., ..-1, .., ..]);
    (groups, tail)
}

fn rotate_half(x: Tensor<4>) -> Tensor<4> {
    let hidden_dim = x.dims()[3];
    let x1 = x.clone().slice(s![.., .., .., ..hidden_dim / 2]);
    let x2 = x.slice(s![.., .., .., hidden_dim / 2..]);
    Tensor::cat(vec![-x2, x1], 3)
}

fn apply_rotary_pos_emb(
    x: Tensor<4>,
    cos: Tensor<3>,
    sin: Tensor<3>,
    unsqueeze_dim: usize,
) -> Tensor<4> {
    let cos = cos.unsqueeze_dim::<4>(unsqueeze_dim);
    let sin = sin.unsqueeze_dim::<4>(unsqueeze_dim);
    let rotary_dim = cos.dims()[3];

    let x_rope = x.clone().slice(s![.., .., .., ..rotary_dim]);
    let x_nope = x.slice(s![.., .., .., rotary_dim..]);
    let x_rope = (x_rope.clone() * cos) + (rotate_half(x_rope) * sin);
    Tensor::cat(vec![x_rope, x_nope], 3)
}
