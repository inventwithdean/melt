use burn::{
    Tensor,
    tensor::{Device, Int},
};

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PRIME_1: u64 = 10007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: i64,
    device: &Device,
) -> Tensor<1, Int> {
    let max_long = i64::MAX as u64;
    let multiplier_max = max_long / unigram_vocab_size.max(1) as u64;
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = (seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    let multipliers: Vec<i64> = (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect();
    Tensor::<1, Int>::from_data(multipliers.as_slice(), device)
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = value.isqrt();
    let mut divisor = 3;
    while divisor <= limit {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}
