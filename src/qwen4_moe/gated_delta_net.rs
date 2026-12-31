use burn::{
    Tensor,
    config::Config,
    module::{Module, Param},
    nn::{
        Linear, LinearConfig, PaddingConfig1d,
        conv::{Conv1d, Conv1dConfig},
    },
    tensor::{
        Bool, DType, Device, Distribution,
        activation::{sigmoid, silu, softplus},
        module::conv1d,
        ops::{ConvOptions, PadMode},
        s,
    },
};

use crate::qwen4_moe::{cache, config, helpers, rms};

// conv_state are all zeros on the first run
fn causal_conv1d_fn(
    hidden_states: Tensor<3>,
    conv_state: Tensor<3>,
    weight: Tensor<3>,
    bias: Option<Tensor<1>>,
) -> (Tensor<3>, Tensor<3>) {
    // hidden_states: (batch_size, conv_dim, seq_len)
    // conv_state: (batch_size, conv_dim, kernel_size - 1)

    // (batch_size, conv_dim, kernel_size - 1 + seq_len)
    let conv_input = Tensor::cat(vec![conv_state, hidden_states], 2);
    // So that first output only looks at all previous K - 1 tokens and current token
    // If K is 4, then first token this turn will get to look at previous 3 tokens (maybe from prefill) and itself

    // Get the last (kernel_size - 1) tokens as the new conv_state
    let kernel_size = weight.dims()[2];
    let new_conv_state = conv_input
        .clone()
        .slice(s![.., .., -(kernel_size as isize - 1)..]);

    let conv_dim = conv_input.dims()[1];
    let out = conv1d(
        conv_input,
        weight,
        bias,
        ConvOptions::new([1], [0], [1], conv_dim),
    );

    (silu(out), new_conv_state)
}

fn causal_conv1d_forward(
    conv1d: &Conv1d,
    hidden_states: Tensor<3>,
    cache: &mut cache::GatedDeltaNetCache,
) -> Tensor<3> {
    // conv1d: The depthwise convolution, whose weights and kernel size will be used
    // hidden_states: (batch_size, channels, seq_len)
    // cache: GatedDeltaNet cache holding conv cache

    let batch_size = hidden_states.dims()[0];
    let weight = conv1d.weight.val();
    let device = hidden_states.device();

    // Get conv cache
    let conv_state = cache.conv_state.take().unwrap_or_else(|| {
        let [conv_dim, _, kernel_size] = weight.dims();
        Tensor::zeros([batch_size, conv_dim, kernel_size - 1], &device)
    });

    let (out, new_conv_state) = causal_conv1d_fn(
        hidden_states,
        conv_state,
        weight,
        conv1d.bias.as_ref().map(|p| p.val()),
    );

    // Update conv cache
    cache.conv_state = Some(new_conv_state);
    out
}

// L2-normalization for keys and queries of GatedDeltaNet
fn l2norm(x: Tensor<4>, eps: f32) -> Tensor<4> {
    // x: (batch_size, num_v_heads, seq_len, k_head_dim)
    let norm = (x.clone().square().sum_dim(3) + eps).sqrt();
    x * norm.recip()
}

// query and key vectors should be L2-normalized
fn burn_chunk_gated_delta_rule(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    chunk_size: usize,
    initial_state: Option<Tensor<4>>,
) -> (Tensor<4>, Tensor<4>) {
    // query: (batch_size, seq_len, num_k_heads, k_head_dim)
    // key:   (batch_size, seq_len, num_k_heads, k_head_dim)
    // value: (batch_size, seq_len, num_v_heads, v_head_dim)

    // decay in log space for each token per value head
    // g: (batch_size, seq_len, num_v_heads)
    // write strength for each token per value head
    // beta: (batch_size, seq_len, num_v_heads)

    // chunk_size: size of chunks along the seq_len dimension

    let [batch_size, seq_len, num_k_heads, k_head_dim] = key.dims();
    let [_, _, num_v_heads, v_head_dim] = value.dims();

    // Each value head has its own state matrix of shape (k_head_dim, v_head_dim)
    let recurrent_state_shape = [batch_size, num_v_heads, k_head_dim, v_head_dim];

    // Grouped value attention factor
    let n_rep = num_v_heads / num_k_heads;
    // each query/key head serves gva_factor concurrent value heads
    // If num_v_heads was 16 and num_k_heads was 8, then each query/key head would serve 2 concurrent value heads

    // Convert query and key to (batch_size, seq_len, num_v_heads, k_head_dim)
    let (query, key) = if n_rep != 1 {
        let query = query
            .unsqueeze_dim::<5>(3) // (batch_size, seq_len, num_k_heads, 1, k_head_dim)
            .expand([batch_size, seq_len, num_k_heads, n_rep, k_head_dim])
            .reshape([batch_size, seq_len, num_k_heads * n_rep, k_head_dim]); // (batch_size, seq_len, num_k_heads * n_rep, k_head_dim)
        let key = key
            .unsqueeze_dim::<5>(3)
            .expand([batch_size, seq_len, num_k_heads, n_rep, k_head_dim])
            .reshape([batch_size, seq_len, num_k_heads * n_rep, k_head_dim]);
        (query, key)
    } else {
        (query, key)
    };

    let query = query.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, k_head_dim)
    let key = key.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, k_head_dim)
    let value = value.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, v_head_dim)
    let beta = beta.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len)
    let decay = g.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len)

    let query = l2norm(query, 1e-6);
    let key = l2norm(key, 1e-6);

    let scaling = (query.dims()[3] as f32).sqrt().recip();
    let query = query * scaling;

    // Padding the seq_len dimension so tensor is perfectly divisible by chunk_size
    let pad_size = (chunk_size - seq_len % chunk_size) % chunk_size;
    let query = query.pad([(0, pad_size), (0, 0)], PadMode::Constant(0.0));
    let key = key.pad([(0, pad_size), (0, 0)], PadMode::Constant(0.0));
    let value = value.pad([(0, pad_size), (0, 0)], PadMode::Constant(0.0));
    let beta = beta.pad([(0, pad_size)], PadMode::Constant(0.0));
    let decay = decay.pad([(0, pad_size)], PadMode::Constant(0.0));

    let total_seq_len = seq_len + pad_size;
    let num_chunks = total_seq_len / chunk_size;

    // A bit of Linear Algebra
    // (I + L) new_values = v_beta
    // new_values = (I + L)^-1 v_beta
    let v_beta = value.clone() * beta.clone().unsqueeze_dim(3);
    let k_beta = key.clone() * beta.unsqueeze_dim(3);

    // because these tensors are already padded to total_seq_len and num_chunks * chunk_size = total_seq_len
    // we can simply reshape them
    let query = query.reshape([batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim]);
    let key = key.reshape([batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim]);
    let k_beta = k_beta.reshape([batch_size, num_v_heads, num_chunks, chunk_size, k_head_dim]);
    let v_beta = v_beta.reshape([batch_size, num_v_heads, num_chunks, chunk_size, v_head_dim]);
    let decay = decay.reshape([batch_size, num_v_heads, num_chunks, chunk_size]);

    let device = query.device();

    // true strictly above the diagonal
    let strictly_upper_mask: Tensor<2, Bool> =
        Tensor::tril_mask([chunk_size, chunk_size], 0, &device); // (chunk_size, chunk_size)

    // [..., t] is the (sum of logs) or (log of products) of decays between the start of the chunk and token t
    let cum_decay = decay.cumsum(3); // (batch_size, num_v_heads, num_chunks, chunk_size)

    //(batch_size, num_v_heads, num_chunks, chunk_size, 1) - (batch_size, num_v_heads, num_chunks, 1, chunk_size)
    // -> (batch_size, num_v_heads, num_chunks, chunk_size, chunk_size)
    let pairwise_decay =
        cum_decay.clone().unsqueeze_dim::<5>(4) - cum_decay.clone().unsqueeze_dim::<5>(3);
    let pairwise_decay = pairwise_decay.mask_fill(
        strictly_upper_mask.unsqueeze_dims(&[0, 1, 2]),
        f32::NEG_INFINITY,
    );

    let pairwise_decay = pairwise_decay.exp(); // (batch_size, num_v_heads, num_chunks, chunk_size, chunk_size)

    // Let's denote batch_size by B
    // (B, num_v_heads, num_chunks, chunk_size, k_head_dim) @ (B, num_v_heads, num_chunks, k_head_dim, chunk_size)
    // -> (B, num_v_heads, num_chunks, chunk_size, chunk_size)
    let ut_system = k_beta.clone().matmul(key.clone().transpose()) * pairwise_decay.clone();

    // (B, num_v_heads, num_chunks, chunk_size, k_head_dim) @ (B, num_v_heads, num_chunks, k_head_dim, chunk_size)
    // -> (B, num_v_heads, num_chunks, chunk_size, chunk_size)
    let intra_chunk_attn = query.clone().matmul(key.clone().transpose()) * pairwise_decay;

    // (B, num_v_heads, num_chunks, chunk_size, k_head_dim) * (B, num_v_heads, num_chunks, chunk_size, 1)
    // -> (B, num_v_heads, num_chunks, chunk_size, k_head_dim)
    let decayed_k_beta = k_beta * cum_decay.clone().exp().unsqueeze_dim(4);

    // Build the inverse by forward substitution
    // We wanted (I + L)^-1, but
    // the inverse of (I + L) always has 1s on the diagonal and 0s above it too
    // that means we can write the inverse as:
    // (I + L)^-1 = I + M
    // where M is also strictly lower triangular
    // ut_system is now -L matrix, let's call it A
    // A = -L, so I + L = I - A
    // Because I + M is the inverse of I - A, multiplying must give I
    // (I - A)(I + M) = I
    // I + M - A - AM = I
    // M = A + AM
    let mut ut_system = -ut_system.tril(-1); // Mask to only keep the strictly lower triangle
    for i in 1..chunk_size {
        // Row i's raw -L weights
        // (B, num_v_heads, num_chunks, 1, i)
        let row = ut_system.clone().slice(s![.., .., .., i, ..i]);
        // The finished top-left i x i block (without the 1s on its diagonal)
        // (B, num_v_heads, num_chunks, i, i)
        let sub = ut_system.clone().slice(s![.., .., .., ..i, ..i]);
        // The substitution corrections from rows 0..i
        // (1, i) @ (i, i) -> (1, i)
        // row is now finished
        let updated = row.clone() + row.matmul(sub);
        ut_system = ut_system.slice_assign(s![.., .., .., i, ..i], updated);
    }
    let eye: Tensor<5> = Tensor::<2>::eye(chunk_size, &device).unsqueeze_dims(&[0, 1, 2]);
    // (I + L)^-1 matrix
    let ut_system = ut_system + eye;

    // We get new_values here, by doing ut_system @ v_beta
    // (B, num_v_heads, num_chunks, chunk_size, chunk_size) @ (B, num_v_heads, num_chunks, chunk_size, v_head_dim)
    // -> (B, num_v_heads, num_chunks, chunk_size, v_head_dim)
    let new_values = ut_system.clone().matmul(v_beta);
    // (B, num_v_heads, num_chunks, chunk_size, chunk_size) @ (B, num_v_heads, num_chunks, chunk_size, k_head_dim)
    // -> (B, num_v_heads, num_chunks, chunk_size, k_head_dim)
    let k_cumdecay = ut_system.matmul(decayed_k_beta);

    // (B, num_v_heads, k_head_dim, v_head_dim)
    let mut last_recurrent_state =
        initial_state.unwrap_or_else(|| Tensor::zeros(recurrent_state_shape, &device));

    let query = query * cum_decay.clone().exp().unsqueeze_dim(4);
    let key = key
        * (cum_decay.clone().slice(s![.., .., .., -1..]) - cum_decay.clone())
            .exp()
            .unsqueeze_dim(4);
    let chunk_decay: Tensor<5> = cum_decay.slice(s![.., .., .., -1..]).exp().unsqueeze_dim(4);

    let mut core_attn_out = vec![];

    for i in 0..num_chunks {
        // (B, num_v_heads, chunk_size, k_head_dim) @ (B, num_v_heads, k_head_dim, v_head_dim)
        // -> (B, num_v_heads, chunk_size, v_head_dim)
        // subtraction is between same shapes
        let v_new = new_values
            .clone()
            .slice(s![.., .., i, .., ..])
            .squeeze_dim(2)
            - k_cumdecay
                .clone()
                .slice(s![.., .., i, .., ..])
                .squeeze_dim(2)
                .matmul(last_recurrent_state.clone());

        // (B, num_v_heads, chunk_size, k_head_dim) @ (B, num_v_heads, k_head_dim, v_head_dim)
        // -> (B, num_v_heads, chunk_size, v_head_dim)
        let inter_chunk_attn = query
            .clone()
            .slice(s![.., .., i, .., ..])
            .squeeze_dim(2)
            .matmul(last_recurrent_state.clone());

        // (B, num_v_heads, chunk_size, chunk_size) @ (B, num_v_heads, chunk_size, v_head_dim)
        // -> (B, num_v_heads, chunk_size, v_head_dim)
        // addition is between same shapes
        let out = inter_chunk_attn
            + intra_chunk_attn
                .clone()
                .slice(s![.., .., i, .., ..])
                .squeeze_dim(2)
                .matmul(v_new.clone());

        core_attn_out.push(out);

        // Get the outer product and store it in the recurrent state
        // (B, num_v_heads, k_head_dim, chunk_size) @ (B, num_v_heads, chunk_size, v_head_dim)
        // -> (B, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = last_recurrent_state
            * chunk_decay
                .clone()
                .slice(s![.., .., i, .., ..])
                .squeeze_dim(2)
            + key
                .clone()
                .slice(s![.., .., i, .., ..])
                .squeeze_dim(2)
                .transpose()
                .matmul(v_new);
    }

    // (B, num_v_heads, chunk_size * num_chunks, v_head_dim)
    let core_attn_out = Tensor::cat(core_attn_out, 2);
    let core_attn_out = core_attn_out.slice(s![.., .., ..seq_len, ..]); // (B, num_v_heads, seq_len, v_head_dim)
    let core_attn_out = core_attn_out.swap_dims(1, 2); // (B, seq_len, num_v_heads, v_head_dim)
    (core_attn_out, last_recurrent_state)
}

fn burn_recurrent_gated_delta_rule(
    query: Tensor<4>,
    key: Tensor<4>,
    value: Tensor<4>,
    g: Tensor<3>,
    beta: Tensor<3>,
    initial_state: Option<Tensor<4>>,
) -> (Tensor<4>, Tensor<4>) {
    // query: (B, seq_len, num_k_heads, k_head_dim)
    // key: (B, seq_len, num_k_heads, k_head_dim)
    // value: (B, seq_len, num_v_heads, v_head_dim)
    // g: (B, seq_len, num_v_heads)
    // beta: (B, seq_len, num_v_heads)
    let [batch_size, seq_len, num_k_heads, k_head_dim] = key.dims();
    let [_, _, num_v_heads, v_head_dim] = value.dims();

    // Grouped Value Attention factor
    let n_rep = num_v_heads / num_k_heads;

    // Convert query and key to (B, seq_len, num_v_heads, k_head_dim)
    let (query, key) = if n_rep != 1 {
        let query = query
            .unsqueeze_dim::<5>(3) // (B, seq_len, num_k_heads, 1, k_head_dim)
            .expand([batch_size, seq_len, num_k_heads, n_rep, k_head_dim])
            .reshape([batch_size, seq_len, num_k_heads * n_rep, k_head_dim]);
        let key = key
            .unsqueeze_dim::<5>(3)
            .expand([batch_size, seq_len, num_k_heads, n_rep, k_head_dim])
            .reshape([batch_size, seq_len, num_k_heads * n_rep, k_head_dim]);
        (query, key)
    } else {
        (query, key)
    };

    let query = query.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, k_head_dim)
    let key = key.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, k_head_dim)
    let value = value.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len, v_head_dim)
    let beta = beta.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len)
    let decay = g.swap_dims(1, 2); // (batch_size, num_v_heads, seq_len)

    let query = l2norm(query, 1e-6);
    let key = l2norm(key, 1e-6);

    let scaling = (query.dims()[3] as f32).sqrt().recip();
    let query = query * scaling;

    let device = query.device();
    // (B, num_v_heads, k_head_dim, v_head_dim)
    let mut last_recurrent_state = if let Some(initial_state) = initial_state {
        initial_state
    } else {
        Tensor::zeros([batch_size, num_v_heads, k_head_dim, v_head_dim], &device)
    };

    let mut core_attn_out = vec![];

    for i in 0..seq_len {
        // Get query, key, value vectors for current token
        let q_t: Tensor<3> = query.clone().slice(s![.., .., i, ..]).squeeze_dim(2); // (B, num_v_heads, k_head_dim)
        let k_t: Tensor<3> = key.clone().slice(s![.., .., i, ..]).squeeze_dim(2); // (B, num_v_heads, k_head_dim)
        let v_t: Tensor<3> = value.clone().slice(s![.., .., i, ..]).squeeze_dim(2); // (B, num_v_heads, v_head_dim)
        // Get decay scalar for current token
        let decay_t: Tensor<4> = decay.clone().slice(s![.., .., i]).exp().unsqueeze_dim(3); // (B, num_v_heads, 1, 1)

        // Fade out the memory matrix by decay factor
        last_recurrent_state = last_recurrent_state * decay_t;

        // Get write strength for this token
        let beta_t = beta.clone().slice(s![.., .., i]); // (B, num_v_heads, 1)

        // Find out what the memory matrix predicts for current key
        // (B, num_v_heads, 1, k_head_dim) @ (B, num_v_heads, k_head_dim, v_head_dim)
        // -> (B, num_v_heads, 1, v_head_dim)
        let kv_mem: Tensor<3> = k_t
            .clone()
            .unsqueeze_dim(2)
            .matmul(last_recurrent_state.clone())
            .squeeze_dim(2); // (B, num_v_heads, v_head_dim)

        // Compute the delta and scale it according to the write strength
        // (B, num_v_heads, v_head_dim)
        let delta = (v_t - kv_mem) * beta_t;

        // Add the effective outer product to memory
        // (B, num_v_heads, k_head_dim, 1) * (B, num_v_heads, 1, v_head_dim)
        // -> (B, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze_dim(3) * delta.unsqueeze_dim(2);

        // Get attention output
        // (B, num_v_heads, 1, k_head_dim) @ (B, num_v_heads, k_head_dim, v_head_dim)
        // -> (B, num_v_heads, 1, v_head_dim)
        let out: Tensor<3> = q_t
            .unsqueeze_dim(2)
            .matmul(last_recurrent_state.clone())
            .squeeze_dim(2); // (B, num_v_heads, v_head_dim)
        core_attn_out.push(out);
    }

    // Combine attention outputs
    let core_attn_out = Tensor::cat(core_attn_out, 1); // (B, seq_len * num_v_heads, v_head_dim)
    let core_attn_out = core_attn_out.reshape([batch_size, seq_len, num_v_heads, v_head_dim]);
    (core_attn_out, last_recurrent_state)
}

#[derive(Module, Debug)]
pub struct Qwen4MoeTextGatedDeltaNet {
    conv1d: Conv1d,
    dt_bias: Param<Tensor<1>>,
    #[allow(non_snake_case)]
    A_log: Param<Tensor<1>>,
    norm: rms::Qwen4MoeTextRMSNormGated,
    out_proj: Linear,
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    // Constants
    num_k_heads: usize,
    num_v_heads: usize,
    k_head_dim: usize,
    v_head_dim: usize,
}

impl Qwen4MoeTextGatedDeltaNet {
    pub fn forward(
        &self,
        hidden_states: Tensor<3>,
        cache: &mut cache::GatedDeltaNetCache,
        attention_mask: Option<Tensor<2, Bool>>,
    ) -> Tensor<3> {
        // hidden_states: (batch_size, seq_len, hidden_dim)
        // attention_mask: (batch_size, seq_len) with true at tokens, false at padding tokens

        let hidden_states = helpers::apply_mask_to_padding_states(hidden_states, attention_mask);
        let [batch_size, seq_len, _] = hidden_states.dims();

        // Calculate key and value dims
        let key_dim = self.num_k_heads * self.k_head_dim;
        let value_dim = self.num_v_heads * self.v_head_dim;

        let mixed_qkv = self.in_proj_qkv.forward(hidden_states.clone()); // (B, seq_len, key_dim * 2 + value_dim)
        let mixed_qkv = mixed_qkv.transpose(); // (B, key_dim * 2 + value_dim, seq_len)

        let z = self.in_proj_z.forward(hidden_states.clone()); // (B, seq_len, value_dim)
        let z = z.reshape([batch_size, seq_len, self.num_v_heads, self.v_head_dim]); // (B, seq_len, num_v_heads, v_head_dim)

        let b = self.in_proj_b.forward(hidden_states.clone()); // (B, seq_len, num_v_heads)
        let a = self.in_proj_a.forward(hidden_states); // (B, seq_len, num_v_heads)

        // Mixes the tokens (by mixing their channels over a short local window) and updates conv_state in cache
        let mixed_qkv = causal_conv1d_forward(&self.conv1d, mixed_qkv, cache); // (B, key_dim * 2 + value_dim, seq_len)
        let mixed_qkv = mixed_qkv.transpose(); // (B, seq_len, key_dim * 2 + value_dim)

        // query/key: (B, seq_len, key_dim)
        // value: (B, seq_len, value_dim)
        let [query, key, value] = mixed_qkv
            .split_with_sizes(vec![key_dim, key_dim, value_dim], 2)
            .try_into()
            .unwrap();

        // (B, seq_len, num_k_heads, k_head_dim)
        let query = query.reshape([batch_size, seq_len, self.num_k_heads, self.k_head_dim]);
        // (B, seq_len, num_k_heads, k_head_dim)
        let key = key.reshape([batch_size, seq_len, self.num_k_heads, self.k_head_dim]);
        // (B, seq_len, num_v_heads, v_head_dim)
        let value = value.reshape([batch_size, seq_len, self.num_v_heads, self.v_head_dim]);

        let beta = sigmoid(b); // (B, seq_len, num_v_heads)
        // (B, seq_len, num_v_heads) + (1, 1, num_v_heads) -> (B, seq_len, num_v_heads)
        // (1, 1, num_v_heads) * (B, seq_len, num_v_heads) -> (B, seq_len, num_v_heads)
        let g = -self
            .A_log
            .val()
            .cast(DType::F32)
            .exp()
            .unsqueeze_dims(&[0, 1])
            * softplus(
                a.cast(DType::F32) + self.dt_bias.val().cast(DType::F32).unsqueeze_dims(&[0, 1]),
                1.0,
            );
        let g = g.cast(query.dtype()); // cast back

        let recurrent_state = cache.recurrent_state.take();
        let (core_attn_out, last_recurrent_state) = match (recurrent_state, seq_len) {
            // Single token decode
            (Some(state), 1) => {
                burn_recurrent_gated_delta_rule(query, key, value, g, beta, Some(state))
            }
            // Prefill (state is None) or multi-token continuation (state is Some)
            (state, _) => burn_chunk_gated_delta_rule(query, key, value, g, beta, 64, state),
        };

        cache.recurrent_state = Some(last_recurrent_state);
        let num_rows = batch_size * seq_len * self.num_v_heads;
        let core_attn_out = core_attn_out.reshape([num_rows, self.v_head_dim]);
        let z = z.reshape([num_rows, self.v_head_dim]);

        let core_attn_out = self.norm.forward(core_attn_out, z);
        let core_attn_out = core_attn_out.reshape([batch_size, seq_len, value_dim]);
        self.out_proj.forward(core_attn_out)
    }
}

#[derive(Config, Debug)]
pub struct Qwen4MoeTextGatedDeltaNetConfig {}

impl Qwen4MoeTextGatedDeltaNetConfig {
    pub fn init(&self, config: &config::TextConfig, device: &Device) -> Qwen4MoeTextGatedDeltaNet {
        let hidden_size = config.hidden_size;
        let num_v_heads = config.linear_num_value_heads;
        let v_head_dim = config.linear_value_head_dim;
        let num_k_heads = config.linear_num_key_heads;
        let k_head_dim = config.linear_key_head_dim;
        let key_dim = k_head_dim * num_k_heads;
        let value_dim = v_head_dim * num_v_heads;
        let conv_kernel_size = config.linear_conv_kernel_dim;
        let layer_norm_epsilon = config.rms_norm_eps;

        let conv_dim = key_dim * 2 + value_dim;
        let conv1d = Conv1dConfig::new(conv_dim, conv_dim, conv_kernel_size)
            .with_bias(false)
            .with_groups(conv_dim)
            .with_padding(PaddingConfig1d::Explicit(
                conv_kernel_size - 1,
                conv_kernel_size - 1,
            ))
            .init(device);
        let dt_bias = Param::from_tensor(Tensor::<1>::ones([num_v_heads], device));

        let dist = Distribution::Uniform(0.01, 16.0);
        let a = Tensor::<1>::random([num_v_heads], dist, device);
        let a_log = Param::from_tensor(a.log());
        let norm = rms::Qwen4MoeTextRMSNormGatedConfig::new(v_head_dim)
            .with_eps(layer_norm_epsilon)
            .init(device);

        let out_proj = LinearConfig::new(value_dim, hidden_size)
            .with_bias(false)
            .init(device);

        let in_proj_qkv = LinearConfig::new(hidden_size, key_dim * 2 + value_dim)
            .with_bias(false)
            .init(device);

        let in_proj_z: Linear = LinearConfig::new(hidden_size, value_dim)
            .with_bias(false)
            .init(device);
        let in_proj_b = LinearConfig::new(hidden_size, num_v_heads)
            .with_bias(false)
            .init(device);
        let in_proj_a = LinearConfig::new(hidden_size, num_v_heads)
            .with_bias(false)
            .init(device);

        Qwen4MoeTextGatedDeltaNet {
            conv1d,
            dt_bias,
            A_log: a_log,
            norm,
            out_proj,
            in_proj_qkv,
            in_proj_z,
            in_proj_b,
            in_proj_a,
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
        }
    }
}
