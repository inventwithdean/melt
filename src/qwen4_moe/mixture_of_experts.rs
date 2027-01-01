use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{Linear, LinearConfig},
    tensor::{
        Bool, DType, Device, IndexingUpdateOp, Int,
        activation::{sigmoid, silu, softmax},
        s,
    },
};

use crate::qwen4_moe::config;

#[derive(Module, Debug)]
pub struct Qwen4MoeTextMLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen4MoeTextMLP {
    pub fn forward(&self, hidden_states: Tensor<3>) -> Tensor<3> {
        // hidden_states: (batch_size, seq_len, hidden_size)

        // (batch_size, seq_len, intermediate_size)
        let intermediate = silu(self.gate_proj.forward(hidden_states.clone()))
            * self.up_proj.forward(hidden_states);
        // (batch_size, seq_len, hidden_size)
        self.down_proj.forward(intermediate)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextMLPConfig {
    intermediate_size: usize,
}

impl Qwen4MoeTextMLPConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextMLP {
        let hidden_size = config.hidden_size;
        let gate_proj = LinearConfig::new(hidden_size, self.intermediate_size)
            .with_bias(false)
            .init(device);
        let up_proj = LinearConfig::new(hidden_size, self.intermediate_size)
            .with_bias(false)
            .init(device);
        let down_proj = LinearConfig::new(self.intermediate_size, hidden_size)
            .with_bias(false)
            .init(device);

        Qwen4MoeTextMLP {
            gate_proj,
            up_proj,
            down_proj,
        }
    }
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextExperts {
    gate_up_proj: Param<Tensor<3>>,
    down_proj: Param<Tensor<3>>,
    num_experts: usize,
}

impl Qwen4MoeTextExperts {
    pub fn forward(
        &self,
        hidden_states: Tensor<2>,
        top_k_index: Tensor<2, Int>,
        top_k_weights: Tensor<2>,
    ) -> Tensor<2> {
        // hidden_states: (num_tokens, hidden_size)
        // The indices of the experts corresponding to top_k scores
        // top_k_index: (num_tokens, top_k)
        // Actual top_k probability scores for each token
        // top_k_weights: (num_tokens, top_k)

        let [num_tokens, top_k] = top_k_index.dims();
        let device = &hidden_states.device();
        let dtype = hidden_states.dtype();

        // (num_tokens * top_k)
        let indices: Vec<i64> = top_k_index
            .into_data()
            .convert::<i64>()
            .try_to_vec()
            .unwrap();

        // Stores token indices per expert
        let mut token_buckets: Vec<Vec<i64>> = vec![Vec::new(); self.num_experts];
        // Stores weight indices per expert
        let mut weight_buckets: Vec<Vec<i64>> = vec![Vec::new(); self.num_experts];

        for token_idx in 0..num_tokens {
            for k in 0..top_k {
                // index in indices
                let flat_idx = token_idx * top_k + k;
                let expert_idx = indices[flat_idx] as usize;
                if expert_idx < self.num_experts {
                    token_buckets[expert_idx].push(token_idx as i64);
                    weight_buckets[expert_idx].push(flat_idx as i64);
                }
            }
        }

        // (num_tokens * top_k)
        let flat_weights = top_k_weights.reshape([num_tokens * top_k]);
        // (num_tokens, hidden_size)
        let mut final_hidden_states = Tensor::zeros_like(&hidden_states);

        for expert_idx in 0..self.num_experts {
            if token_buckets[expert_idx].is_empty() {
                continue;
            }
            // Get all token indices for this expert
            let token_ids =
                Tensor::<1, Int>::from_data(token_buckets[expert_idx].as_slice(), device);
            // Get weight indices for the corresponding tokens
            // these are flat indices meant to be used on flattened top_k_weights
            let weight_ids =
                Tensor::<1, Int>::from_data(weight_buckets[expert_idx].as_slice(), device);

            // Gather tokens: (n_hits, hidden_size)
            let current_state = hidden_states.clone().select(0, token_ids.clone());

            // gate_up_proj's shape is (num_experts, 2 * moe_intermediate_size, hidden_size)
            let gate_up_w: Tensor<2> = self
                .gate_up_proj
                .val()
                .slice(s![expert_idx, .., ..])
                .squeeze_dim(0)
                .transpose(); // (hidden_size, 2 * moe_intermediate_size)

            // (n_hits, hidden_size) @ (hidden_size, 2 * moe_intermediate_size)
            // -> (n_hits, 2 * moe_intermediate_size)
            // Both gate and up are (n_hits, moe_intermediate_size)
            let [gate, up] = current_state
                .matmul(gate_up_w)
                .chunk(2, 1)
                .try_into()
                .unwrap();

            let current_hidden = silu(gate) * up; // (n_hits, moe_intermediate_size)

            let down_w: Tensor<2> = self
                .down_proj
                .val()
                .slice(s![expert_idx, .., ..])
                .squeeze_dim(0)
                .transpose(); // (moe_intermediate_size, hidden_size)

            // (n_hits, moe_intermediate_size) @ (moe_intermediate_size, hidden_size)
            // -> (n_hits, hidden_size)
            let current_hidden = current_hidden.matmul(down_w);

            // (n_hits, 1)
            let weights: Tensor<2> = flat_weights.clone().select(0, weight_ids).unsqueeze_dim(1);
            // (n_hits, hidden_size)
            let weighted = current_hidden * weights.cast(dtype);

            // Add to final hidden states
            final_hidden_states =
                final_hidden_states.select_assign(0, token_ids, weighted, IndexingUpdateOp::Add);
        }
        final_hidden_states
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextExpertsConfig {}

impl Qwen4MoeTextExpertsConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextExperts {
        let gate_up_proj = Param::from_tensor(Tensor::<3>::empty(
            [
                config.num_experts,
                2 * config.moe_intermediate_size,
                config.hidden_size,
            ],
            device,
        ));
        let down_proj = Param::from_tensor(Tensor::<3>::empty(
            [
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
            ],
            device,
        ));
        Qwen4MoeTextExperts {
            gate_up_proj,
            down_proj,
            num_experts: config.num_experts,
        }
    }
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextTopKRouter {
    // (num_experts, hidden_size)
    weight: Param<Tensor<2>>,
    top_k: usize,
}

impl Qwen4MoeTextTopKRouter {
    pub fn forward(&self, hidden_states: Tensor<2>) -> (Tensor<2>, Tensor<2>, Tensor<2, Int>) {
        // hidden_states: (num_tokens, hidden_size)

        let dtype = hidden_states.dtype();
        // (num_tokens, hidden_size) @ (hidden_size, num_experts)
        // -> (num_tokens, num_experts)
        let router_logits = hidden_states.matmul(self.weight.val().transpose());
        // softmax in FP32
        let router_probs = softmax(router_logits.clone().cast(DType::F32), 1); // (num_tokens, num_experts)
        // Both are (num_tokens, top_k)
        let (router_top_value, router_indices) = router_probs.topk_with_indices(self.top_k, 1);
        // Normalize again along the selected experts
        let router_scores = router_top_value.clone() / router_top_value.sum_dim(1);
        let router_scores = router_scores.cast(dtype); // cast back

        (router_logits, router_scores, router_indices)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextTopKRouterConfig {}

impl Qwen4MoeTextTopKRouterConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextTopKRouter {
        let top_k = config.num_experts_per_tok;
        let weight = Param::from_tensor(Tensor::zeros(
            [config.num_experts, config.hidden_size],
            device,
        ));
        Qwen4MoeTextTopKRouter { weight, top_k }
    }
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextSparseMoeBlock {
    gate: Qwen4MoeTextTopKRouter,
    experts: Qwen4MoeTextExperts,
    shared_expert: Qwen4MoeTextMLP,
    shared_expert_gate: Linear,
}

impl Qwen4MoeTextSparseMoeBlock {
    pub fn forward(&self, hidden_states: Tensor<3>) -> Tensor<3> {
        // hidden_states: (batch_size, seq_len, hidden_size)
        let [batch_size, seq_len, hidden_size] = hidden_states.dims();

        let shared_expert_output = self
            .shared_expert
            .forward(hidden_states.clone())
            .reshape([batch_size * seq_len, hidden_size]); // (num_tokens, hidden_size)

        let hidden_states_reshaped = hidden_states.reshape([batch_size * seq_len, hidden_size]); // (num_tokens, hidden_size)
        let (_, routing_weights, selected_experts) =
            self.gate.forward(hidden_states_reshaped.clone());
        let expert_output = self.experts.forward(
            hidden_states_reshaped.clone(),
            selected_experts,
            routing_weights,
        );

        // (num_tokens, hidden_size)
        let shared_expert_output =
            sigmoid(self.shared_expert_gate.forward(hidden_states_reshaped)) * shared_expert_output;

        let expert_output = expert_output + shared_expert_output;
        expert_output.reshape([batch_size, seq_len, hidden_size])
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextSparseMoeBlockConfig {}

impl Qwen4MoeTextSparseMoeBlockConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextSparseMoeBlock {
        let gate = Qwen4MoeTextTopKRouterConfig::new().init(config, device);
        let experts = Qwen4MoeTextExpertsConfig::new().init(config, device);
        let shared_expert =
            Qwen4MoeTextMLPConfig::new(config.shared_expert_intermediate_size).init(config, device);
        let shared_expert_gate = LinearConfig::new(config.hidden_size, 1)
            .with_bias(false)
            .init(device);

        Qwen4MoeTextSparseMoeBlock {
            gate,
            experts,
            shared_expert,
            shared_expert_gate,
        }
    }
}
