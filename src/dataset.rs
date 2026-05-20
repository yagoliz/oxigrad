use rand::prelude::*;
use rand::rngs::Xoshiro256PlusPlus;
use rand_distr::Normal;

// This is a very simple linspace implementation
fn linspace(start: f32, end: f32, samples: u32) -> Vec<f32> {
    let step = (end - start) / ((samples - 1) as f32);
    (0..samples).map(|i| start + step * i as f32).collect()
}

// Dataset struct
pub struct MoonDataset {
    pub points: Vec<(f32, f32)>,
    pub labels: Vec<i32>,
}

impl MoonDataset {
    pub fn make_moon(samples: u32, noise: Option<f32>, seed: Option<u64>) -> MoonDataset {
        let nin = samples / 2;
        let nout = samples - nin;

        let sample_space_out = linspace(0.0, std::f32::consts::PI, nout);
        let sample_space_in = linspace(0.0, std::f32::consts::PI, nin);

        // Getting the points
        let (mut points, labels): (Vec<(f32, f32)>, Vec<i32>) = sample_space_out
            .iter()
            .map(|v| ((v.cos(), v.sin()), -1))
            .chain(
                sample_space_in
                    .iter()
                    .map(|v| ((1.0 - v.cos(), 1.0 - v.sin() - 0.5), 1)),
            )
            .unzip();

        // Get rng for noise and shuffling operations
        let mut rng = match seed {
            Some(s) => Xoshiro256PlusPlus::seed_from_u64(s),
            None => rand::make_rng(),
        };

        // Adding noise
        if let Some(scale) = noise {
            let normal = Normal::new(0.0, scale).unwrap();

            for (vx, vy) in points.iter_mut() {
                *vx += normal.sample(&mut rng);
                *vy += normal.sample(&mut rng);
            }
        }

        // Shuffling: We need 3 steps for this
        let mut combined: Vec<((f32, f32), i32)> = points.into_iter().zip(labels).collect();
        combined.shuffle(&mut rng);
        let (points, labels) = combined.into_iter().unzip();

        MoonDataset { points, labels }
    }
}
