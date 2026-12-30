use burn::{
    Tensor,
    tensor::{activation::silu, module::conv1d, ops::ConvOptions, s},
};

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
    let total_len = conv_input.dims()[2];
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
