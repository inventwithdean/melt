use melt::qwen4_moe::config::ModelConfig;

fn main() {
    let config = ModelConfig::new("config.json");
    println!("{:?}", config);
    println!("Hello, world! This is melt engine.");
}
