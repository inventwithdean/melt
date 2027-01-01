use burn::{Tensor, tensor::Int};

use crate::qwen4_moe::config;

// Fixed size cache for Gated Delta Network layers
// conv_state is for depthwise convolutions that mix channels of tokens
// recurrent_state is the fast-weight associative memory of the layer
pub struct GatedDeltaNetCache {
    // (batch, conv_dim, kernel_size - 1)
    pub conv_state: Option<Tensor<3>>,
    // (batch, num_v_heads, head_k_dim, head_v_dim)
    pub recurrent_state: Option<Tensor<4>>,
}

// KV Cache for Qwen Sparse Attention layers
pub struct QwenSparseAttentionCache {
    // (batch, num_k_heads, seq_len, head_dim)
    pub keys: Option<Tensor<4>>,
    // (batch, num_v_heads, seq_len, head_dim)
    pub values: Option<Tensor<4>>,
}

// Cache for Per-Layer Embeddings
pub struct PerLayerEmbeddingCache {
    pub conv_state: Option<Tensor<3>>,
    pub ngram_context: Option<Tensor<2, Int>>,
}

pub enum LayerCache {
    GatedDeltaNet(GatedDeltaNetCache),
    QwenSparseAttention(QwenSparseAttentionCache),
}

pub struct ModelCache {
    pub layers: Vec<LayerCache>,
    pub ple_caches: Vec<PerLayerEmbeddingCache>,
}

impl ModelCache {
    pub fn new(layer_types: &[config::LayerType], num_ple_layers: usize) -> Self {
        let layers = layer_types
            .iter()
            .map(|t| match t {
                config::LayerType::LinearAttention => {
                    LayerCache::GatedDeltaNet(GatedDeltaNetCache {
                        conv_state: None,
                        recurrent_state: None,
                    })
                }
                config::LayerType::FullAttention => {
                    LayerCache::QwenSparseAttention(QwenSparseAttentionCache {
                        keys: None,
                        values: None,
                    })
                }
            })
            .collect();
        let ple_caches = (0..num_ple_layers)
            .map(|_| PerLayerEmbeddingCache {
                conv_state: None,
                ngram_context: None,
            })
            .collect();
        Self { layers, ple_caches }
    }
}
