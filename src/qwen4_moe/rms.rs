use burn::{
    Tensor,
    config::Config,
    module::Module,
    tensor::{DType, Device, activation::sigmoid},
};

#[derive(Module, Debug)]
pub struct Qwen4MoeTextRMSNorm {
    weight: Tensor<1>,
    eps: f32,
    group_size: Option<usize>,
}

impl Qwen4MoeTextRMSNorm {
    pub fn forward<const D: usize>(&self, hidden_states: Tensor<D>) -> Tensor<D> {
        // hidden_states: (.., .., H)
        let input_dtype = hidden_states.dtype();
        let hidden_states = hidden_states.cast(DType::F32);
        let input_shape = hidden_states.shape(); // Save for later use

        let hidden_size = hidden_states.dims().last().unwrap().clone();

        assert_eq!(
            hidden_size,
            self.weight.dims()[0],
            "Qwen4MoeTextRMSNorm forward: hidden_size mismatch with weight dims."
        );

        let rows: usize = input_shape.num_elements() / hidden_size;

        let group_size = self.group_size.unwrap_or(hidden_size);
        // number of groups per vector (4 for  Hyper connection, 1 for regular hidden norm)
        let num_groups = hidden_size / group_size;

        let hidden_states = hidden_states.reshape([rows, num_groups, group_size]);

        // root mean square across groups
        let rms = (hidden_states.clone().square().mean_dim(2) + self.eps).sqrt(); // (rows, num_groups, 1)
        // (rows, num_groups, group_size) * (rows, num_groups, 1) -> (rows, num_groups, group_size)
        let hidden_states = hidden_states * rms.recip();

        let hidden_states = hidden_states.reshape([rows, hidden_size]); // (rows, hidden_size)
        let hidden_states: Tensor<2> =
            hidden_states * (1.0 + self.weight.clone().cast(DType::F32).unsqueeze_dim::<2>(0));
        hidden_states.reshape(input_shape).cast(input_dtype)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextRMSNormConfig {
    hidden_size: usize,
    #[config(default = 1e-6)]
    eps: f32,
    group_size: Option<usize>,
}

impl Qwen4MoeTextRMSNormConfig {
    pub fn init(&self, device: &Device) -> Qwen4MoeTextRMSNorm {
        if let Some(group_size) = self.group_size {
            // Make sure hidden_size is cleanly divisible into groups of group_size size
            assert_eq!(
                self.hidden_size % group_size,
                0,
                "Qwen4MoeTextRMSNormConfig init: hidden_size not divisible by group_size"
            );
        }
        let weight = Tensor::<1>::zeros([self.hidden_size], device);
        Qwen4MoeTextRMSNorm {
            weight,
            eps: self.eps,
            group_size: self.group_size,
        }
    }
}

// Only used in Qwen4MoeTextGatedDeltaNet
// both hidden_states and gate are 2D tensors
// activation: sigmoid
#[derive(Module, Debug)]
pub struct Qwen4MoeTextRMSNormGated {
    weight: Tensor<1>,
    eps: f32,
}

impl Qwen4MoeTextRMSNormGated {
    pub fn forward(&self, hidden_states: Tensor<2>, gate: Tensor<2>) -> Tensor<2> {
        let input_dtype = hidden_states.dtype();
        let hidden_states = hidden_states.cast(DType::F32);
        // root mean square
        let rms = (hidden_states.clone().square().mean_dim(1) + self.eps).sqrt();
        let hidden_states = hidden_states * rms.recip();
        // (rows, hidden_size) * (1, hidden_size)  = (rows, hidden_size)
        let hidden_states = hidden_states * self.weight.clone().cast(DType::F32).unsqueeze_dim(0);
        let hidden_states = hidden_states * sigmoid(gate.cast(DType::F32));
        hidden_states.cast(input_dtype)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextRMSNormGatedConfig {
    hidden_size: usize,
    #[config(default = 1e-6)]
    eps: f32,
}

impl Qwen4MoeTextRMSNormGatedConfig {
    pub fn init(&self, device: &Device) -> Qwen4MoeTextRMSNormGated {
        let weight = Tensor::<1>::ones([self.hidden_size], device);
        Qwen4MoeTextRMSNormGated {
            weight,
            eps: self.eps,
        }
    }
}
