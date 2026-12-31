use burn::{Tensor, tensor::Bool};

pub fn apply_mask_to_padding_states(
    hidden_states: Tensor<3>,
    attention_mask: Option<Tensor<2, Bool>>,
) -> Tensor<3> {
    // hidden_states: (batch_size, seq_len, hidden_dim)
    // attention_mask: (batch_size, seq_len)
    if let Some(mask) = attention_mask {
        let dtype = hidden_states.dtype();
        let mask = mask.clone().unsqueeze_dim::<3>(2).float().cast(dtype);
        hidden_states * mask
    } else {
        hidden_states
    }
}
