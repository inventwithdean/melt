use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{
        Embedding, EmbeddingConfig, Linear, LinearConfig,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{
        Bool, Device, Int,
        activation::{sigmoid, silu},
        s,
    },
};

use crate::qwen4_moe::{
    cache, config, helpers,
    rms::{self, Qwen4MoeTextRMSNormConfig},
};

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: i64,
) -> Vec<i64> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab_size.max(1) as u64;
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = (seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = value.isqrt();
    let mut divisor = 3;
    while divisor <= limit {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextNGramEmbedding {
    ngram_embedding: Embedding,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Tensor<1, Int>,
    ngram_heads_offsets: Tensor<1, Int>,
    ngram_size: usize,
    ngram_heads: usize,
    embedding_dim: usize,
    heads_per_ngram: usize,
    ple_layer_idx: usize,
    context_len: usize,
    eos_token_id: i64,
}

impl Qwen4MoeTextNGramEmbedding {
    fn shift_right_ignore_eos(&self, token_ids: Tensor<2, Int>, shift: usize) -> Tensor<2, Int> {
        // token_ids: (batch_size, seq_len)
        // e.g. [A, B, EOS, C, D] and shift = 2 (what was the token 2 steps before you)
        if shift == 0 {
            return token_ids;
        }

        let [batch_size, seq_len] = token_ids.dims();
        let device = &token_ids.device();
        let positions = Tensor::arange(0..seq_len, device);

        // get EOS indices, everything else set to -1
        // [-1, -1, 2, -1, -1]
        let eos_positions = positions
            .clone()
            .unsqueeze_dim::<2>(0) // (1, seq_len)
            .mask_fill(token_ids.clone().not_equal_scalar(self.eos_token_id), -1); // (batch_size, seq_len)

        // latest EOS index at or before t
        // [-1, -1, 2, 2, 2]
        let previous_eos_inclusive = eos_positions.cummax(1); // (batch_size, seq_len)

        // latest EOS index strictly before t
        // [-1, -1, -1, 2, 2]
        let previous_eos = Tensor::cat(
            vec![
                Tensor::full([batch_size, 1], -1, device), // (batch_size, 1)
                previous_eos_inclusive.slice(s![.., ..-1]), // (batch_size, seq_len - 1)
            ],
            1,
        ); // (batch_size, seq_len)
        // index where the current segment began
        // [0, 0, 0, 3, 3]
        let segment_start = previous_eos + 1;

        // how many tokens into the current segment are we
        // [0, 1, 2, 0, 1]
        // (1, seq_len) - (batch_size, seq_len) -> (batch_size, seq_len)
        let position_in_segment = positions.clone().unsqueeze_dim(0) - segment_start;

        // the index we need to copy from
        // [-2, -1, 0, 1, 2]
        let source_positions = positions - shift as i64; // (seq_len)

        // [0, 0, 0, 1, 2] expanded to (batch_size, seq_len)
        let gather_positions = source_positions
            .clone()
            .clamp_min(0)
            .unsqueeze_dim::<2>(0) // (1, seq_len)
            .expand([batch_size, seq_len]);

        // indexing [A, B, EOS, C, D] at [0, 0, 0, 1, 2] -> [A, A, A, B, EOS]
        let shifted = token_ids.gather(1, gather_positions);
        // position_in_segment >= 2: [false, false, true, false, false]
        // source_positions >= 0: [false, false, true, true, true]
        // &: [false, false, true, false, false] (only index 2 is allowed to keep its token)
        // (batch_size, seq_len) & (1, seq_len) -> (batch_size, seq_len)
        let valid = (position_in_segment.greater_equal_scalar(shift as i64))
            & (source_positions.unsqueeze_dim(0).greater_equal_scalar(0));
        // [A, A, A, B, EOS] with invalid slots masked: [EOS, EOS, A, EOS, EOS]
        shifted.mask_fill(valid.bool_not(), self.eos_token_id as i64)
    }

    pub fn forward(&self, input_ids: Tensor<2, Int>, cache: &mut cache::ModelCache) -> Tensor<3> {
        // inputs_ids: (batch_size, seq_len)

        let device = &input_ids.device();
        let [batch_size, seq_len] = input_ids.dims();

        // (batch_size, context_len)
        let previous_ctx = cache.ple_caches[self.ple_layer_idx]
            .ngram_context
            .take()
            .unwrap_or_else(|| {
                Tensor::full([batch_size, self.context_len], self.eos_token_id, device)
            });

        // (batch_size, context_len + seq_len)
        let token_history = Tensor::cat(vec![previous_ctx, input_ids], 1);

        // Update the cache
        cache.ple_caches[self.ple_layer_idx].ngram_context =
            Some(token_history.clone().slice(s![.., seq_len..]));

        // runs for  0, 1 and 2 (ngram_size is 3)
        let shifted_tokens: Vec<Tensor<2, Int>> = (0..self.ngram_size)
            .map(|shift| self.shift_right_ignore_eos(token_history.clone(), shift))
            .collect();

        // runs for 2 and 3 (ngram_size + 1 = 4), as this model only has bigrams and trigrams
        let blocks: Vec<Tensor<3, Int>> = (2..self.ngram_size + 1)
            .map(|ngram| {
                let start_idx = (ngram - 2) * self.heads_per_ngram;
                let end_idx = start_idx + self.heads_per_ngram;
                // (batch_size, context_len + seq_len) * ()
                let mut mixed_ids = shifted_tokens[0].clone() * self.layer_multipliers[0];
                for position in 1..ngram {
                    mixed_ids = mixed_ids.bitwise_xor(
                        shifted_tokens[position].clone() * self.layer_multipliers[position],
                    )
                }
                let head_vocab_sizes = self
                    .ngram_heads_vocab_sizes
                    .clone()
                    .slice(s![start_idx..end_idx]);
                let head_offsets = self
                    .ngram_heads_offsets
                    .clone()
                    .slice(s![start_idx..end_idx]);
                let ngram_ids = mixed_ids
                    .unsqueeze_dim::<3>(2)
                    .remainder(head_vocab_sizes.unsqueeze_dims::<3>(&[0, 1]));
                ngram_ids + head_offsets.unsqueeze_dims(&[0, 1])
            })
            .collect();

        let ngram_ids = Tensor::cat(blocks, 2).slice(s![.., self.context_len.., ..]);
        let ngram_ids = ngram_ids.reshape([batch_size * seq_len, self.ngram_heads]);
        self.ngram_embedding
            .forward(ngram_ids) // (batch_size * seq_len, n_gram_heads, head_dim)
            .reshape([batch_size, seq_len, self.embedding_dim]) // (batch_size, seq_len, n_gram_heads * head_dim)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextNGramEmbeddingConfig {
    embedding_dim: usize,
    ple_layer_index: usize,
}

impl Qwen4MoeTextNGramEmbeddingConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextNGramEmbedding {
        let ngram_size = config.ngram_size; // 3 for this model
        let context_len = ngram_size - 1; // 2

        let heads_per_ngram = config.heads_per_ngram; // 8 for this model
        let ngram_heads = (ngram_size - 1) * heads_per_ngram; // 16

        let unigram_vocab_size = config.vocab_size; // 248320 for this model
        let ngram_vocab_size_base = config.ngram_vocab_size_base; // 10_000_000
        let head_dim_per_ngram = self.embedding_dim / ngram_heads;

        let seed = config.seed;
        let eos_token_id = config.eos_token_id; // 248044 for this model

        let mut head_vocab_sizes = vec![];
        let mut head_offsets = vec![];
        let mut total_vocab_size = 0;

        for head_idx in 0..ngram_heads {
            // This model only has 1 PLE layer, so ple_layer_index is 0, and global_head_idx is same has head_idx
            let global_head_idx = self.ple_layer_index * ngram_heads + head_idx;
            let size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total_vocab_size);
            total_vocab_size += size;
        }

        let layer_multipliers =
            build_layer_multipliers(unigram_vocab_size, ngram_size, self.ple_layer_index, seed);

        let ngram_heads_vocab_sizes: Tensor<1, Int> =
            Tensor::from_data(head_vocab_sizes.as_slice(), device);
        let ngram_heads_offsets = Tensor::<1, Int>::from_data(head_offsets.as_slice(), device);
        let ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by;
        let padded_vocab_size =
            total_vocab_size.div_ceil(ngram_vocab_divisor) * ngram_vocab_divisor;
        let ngram_embedding =
            EmbeddingConfig::new(padded_vocab_size, head_dim_per_ngram).init(device);

        Qwen4MoeTextNGramEmbedding {
            ngram_embedding,
            layer_multipliers,
            ngram_heads_vocab_sizes,
            ngram_heads_offsets,
            ngram_size,
            ngram_heads,
            embedding_dim: self.embedding_dim,
            heads_per_ngram,
            ple_layer_idx: self.ple_layer_index,
            context_len,
            eos_token_id: eos_token_id as i64,
        }
    }
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextPLELayer {
    ple_embedding: Qwen4MoeTextNGramEmbedding,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: rms::Qwen4MoeTextRMSNorm,
    norm_query: rms::Qwen4MoeTextRMSNorm,
    norm_conv: rms::Qwen4MoeTextRMSNorm,
    conv1d: Conv1d,
    // Constants
    hc_count: usize,
    hidden_size: usize,
    ple_layer_idx: usize,
    short_conv_state_len: usize,
}

impl Qwen4MoeTextPLELayer {
    fn short_conv(&self, hidden_states: Tensor<3>, cache: &mut cache::ModelCache) -> Tensor<3> {
        // hidden_states: (batch_size, seq_len, hidden_dim)

        let [batch_size, seq_len, hidden_dim] = hidden_states.dims();

        let hidden_states = hidden_states.transpose(); // (batch_size, hidden_dim, seq_len)

        let device = &hidden_states.device();

        // (batch_size, hidden_dim, short_conv_state_len)
        let previous_ctx = cache.ple_caches[self.ple_layer_idx]
            .conv_state
            .take()
            .unwrap_or_else(|| {
                Tensor::zeros([batch_size, hidden_dim, self.short_conv_state_len], device)
            });

        let hidden_states = Tensor::cat(vec![previous_ctx, hidden_states], 2); // (batch_size, hidden_dim, seq_len + short_conv_state_len)

        // update the cache with pre-conv activations
        cache.ple_caches[self.ple_layer_idx].conv_state =
            Some(hidden_states.clone().slice(s![.., .., seq_len..]));

        silu(self.conv1d.forward(hidden_states)).transpose() // (batch_size, seq_len, hidden_dim)
    }
    pub fn forward(
        &self,
        hidden_states: Tensor<3>,
        input_ids: Tensor<2, Int>,
        cache: &mut cache::ModelCache,
        conv_mask: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        let [batch_size, seq_len, _] = hidden_states.dims();
        let embeddings = self.ple_embedding.forward(input_ids, cache); //(batch_size, seq_len, embedding_dim)
        let key_normed = self
            .norm_key
            .forward(self.key_proj.forward(embeddings.clone()))
            .reshape([batch_size, seq_len, self.hc_count, self.hidden_size]);
        let value = self.value_proj.forward(embeddings);
        let query_normed = self.norm_query.forward(hidden_states).reshape([
            batch_size,
            seq_len,
            self.hc_count,
            self.hidden_size,
        ]);
        let gate = (key_normed * query_normed).sum_dim(3) / (self.hidden_size as f32).sqrt();
        let gate = gate.clone().abs().clamp_min(1e-6).sqrt() * gate.sign();
        let gated_value = sigmoid(gate) * value.unsqueeze_dim(2); // (batch_size, seq_len, hc_count, hidden_size)
        let mut gated_value =
            gated_value.reshape([batch_size, seq_len, self.hc_count * self.hidden_size]);
        let mut gated_value_normed = self.norm_conv.forward(gated_value.clone()); // (batch_size, seq_len, hc_count * hidden_size)

        if let Some(mask) = conv_mask {
            gated_value = helpers::apply_mask_to_padding_states(gated_value, Some(mask.clone()));
            gated_value_normed =
                helpers::apply_mask_to_padding_states(gated_value_normed, Some(mask));
        }
        let output = gated_value + self.short_conv(gated_value_normed, cache);
        output
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextPLELayerConfig {
    ple_layer_index: usize,
}

impl Qwen4MoeTextPLELayerConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextPLELayer {
        let hidden_size = config.hidden_size;
        let hc_count = config.hc_count;
        let ple_embed_dim = config.ple_embed_dim;
        let hc_hidden_size = hidden_size * hc_count;
        let ple_embedding =
            Qwen4MoeTextNGramEmbeddingConfig::new(ple_embed_dim, self.ple_layer_index)
                .init(config, device);
        let conv_kernel_size = config.ple_conv_kernel_size;
        let conv_dilation = config.ngram_size;
        let short_conv_state_len = (conv_kernel_size - 1) * conv_dilation;
        let key_proj = LinearConfig::new(ple_embed_dim, hc_hidden_size)
            .with_bias(false)
            .init(device);
        let value_proj = LinearConfig::new(ple_embed_dim, hidden_size)
            .with_bias(false)
            .init(device);
        let norm_key = Qwen4MoeTextRMSNormConfig::new(hc_hidden_size)
            .with_group_size(Some(hidden_size))
            .with_eps(config.rms_norm_eps)
            .init(device);
        let norm_query = Qwen4MoeTextRMSNormConfig::new(hc_hidden_size)
            .with_group_size(Some(hidden_size))
            .with_eps(config.rms_norm_eps)
            .init(device);
        let norm_conv = Qwen4MoeTextRMSNormConfig::new(hc_hidden_size)
            .with_group_size(Some(hidden_size))
            .with_eps(config.rms_norm_eps)
            .init(device);

        let conv1d = Conv1dConfig::new(hc_hidden_size, hc_hidden_size, conv_kernel_size)
            .with_groups(hc_hidden_size)
            .with_dilation(conv_dilation)
            .with_bias(false)
            .init(device);

        Qwen4MoeTextPLELayer {
            ple_embedding,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            hc_count,
            hidden_size,
            ple_layer_idx: self.ple_layer_index,
            short_conv_state_len,
        }
    }
}
