use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{Device, Int, s},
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
    // invalid/future/incomplete groups are already filler with -inf
    // scores: (batch_size, seq_query, key_group)

    let [batch_size, seq_query, key_group] = scores.dims();
    let k = budget.min(key_group);

    if k == 0 {
        return Tensor::zeros([batch_size, seq_query, 0], &scores.device());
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
