use burn::{
    Tensor,
    config::Config,
    module::Module,
    nn::{Linear, LinearConfig},
    tensor::{Device, activation::silu},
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
    pub fn init(&self, config: config::TextConfig, device: &Device) -> Qwen4MoeTextMLP {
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
