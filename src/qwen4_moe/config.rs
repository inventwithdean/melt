use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

fn default_seed() -> i64 {
    1234
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub partial_rotary_factor: f32,
    pub rope_theta: usize,
    pub rope_type: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub head_dim: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    // Gated Delta Net
    pub linear_conv_kernel_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub rms_norm_eps: f32,
    // Mixture of Experts
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub shared_expert_intermediate_size: usize,
    // Per-Layer Embeddings
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub eos_token_id: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    // Hyper Connections
    pub hc_count: usize,
    pub hc_lowrank: usize,
    #[serde(default = "default_seed")]
    pub seed: i64,
    // Qwen Sparse Attention
    pub max_position_embeddings: usize,
    pub rope_parameters: RopeParams,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,
    // Layers
    pub layer_types: Vec<LayerType>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub text_config: TextConfig,
}

impl ModelConfig {
    pub fn new(path: &str) -> Self {
        let json_str = std::fs::read_to_string(path).unwrap();
        serde_json::from_str(&json_str).unwrap()
    }
}
