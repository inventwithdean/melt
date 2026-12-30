use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Deserialize)]
struct TextConfig {
    layer_types: Vec<LayerType>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    text_config: TextConfig,
}

impl ModelConfig {
    pub fn new(path: &str) -> Self {
        let json_str = std::fs::read_to_string(path).unwrap();
        serde_json::from_str(&json_str).unwrap()
    }
}
