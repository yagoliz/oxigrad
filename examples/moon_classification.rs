use oxigrad::dataset::MoonDataset;
use oxigrad::nn::{MLP, Module};
use oxigrad::value::Value;

fn loss(model: &MLP, dataset: &MoonDataset) -> (Value, f32) {
    let inputs: Vec<Vec<Value>> = dataset
        .points
        .iter()
        .map(|(x, y)| vec![Value::new(*x), Value::new(*y)])
        .collect();

    let scores: Vec<Vec<Value>> = inputs.iter().map(|v| model.call(v.clone())).collect();

    let losses = scores.iter().zip(dataset.labels.clone()).map(|(val, y)| {
        let loss = val.into_iter().fold(Value::new(0.0), |acc, v| acc + v);
        (1.0 + (-1.0 * y as f32) * loss).relu()
    });

    let mut data_loss = losses
        .clone()
        .into_iter()
        .fold(Value::new(0.0), |acc, v| acc + v);
    data_loss = data_loss * (1.0 / (losses.len() as f32));

    let alpha = 1e-4f32;
    let reg_loss = model
        .parameters()
        .iter()
        .fold(Value::new(0.0), |acc, v| acc + v * v)
        * alpha;

    let total_loss = data_loss + reg_loss;
    let accuracy = scores
        .iter()
        .zip(dataset.labels.clone())
        .fold(0, |acc, (s, y)| {
            let score = s.into_iter().fold(Value::new(0.0), |acc, v| acc + v);
            acc + ((y > 0) == (score.data() > 0.0)) as u32
        });

    (total_loss, accuracy as f32 / dataset.labels.len() as f32)
}

fn main() {
    let dataset = MoonDataset::make_moon(100, Some(0.01), None);
    let model = MLP::new(vec![2, 16, 16], 1);

    for i in 0..100 {
        let (total_loss, acc) = loss(&model, &dataset);

        model.zero_grad();
        total_loss.backward();

        let learning_rate = 1.0 - 0.9 * i as f32 / 100.0;
        for p in model.parameters() {
            let current_data = p.data();
            let current_grad = p.grad();
            p.update(current_data - learning_rate * current_grad);
        }

        println!(
            "Step {}: Loss - {}; Accuracy - {}",
            i,
            total_loss.data(),
            acc
        );
    }
}
