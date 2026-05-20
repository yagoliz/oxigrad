use rand::RngExt;

use crate::value::Value;

// This trait is somewhat equivalent to torch's nn.Module
// However, the zero_grad function needs to be implemented per Module type
pub trait Module {
    // Classic torch-like grad zeroing.
    fn zero_grad(&self);

    // Get NN params as a list
    fn parameters(&self) -> Vec<Value>;
}

// Simple neuron class
pub struct Neuron {
    pub w: Vec<Value>,
    pub b: Value,
    pub nonlin: bool,
}

impl Neuron {
    pub fn new(nelem: u32, nonlin: Option<bool>) -> Self {
        let mut rng = rand::rng();
        assert!(nelem > 0, "Number of elements must be greater than 0");
        Neuron {
            w: (0..nelem)
                .map(|_| Value::new(rng.random_range(-1.0f32..1.0f32)))
                .collect(),
            b: Value::new(0.0),
            nonlin: nonlin.unwrap_or(false),
        }
    }

    pub fn call(&self, x: Vec<Value>) -> Value {
        assert!(
            x.len() == self.w.len(),
            "Input and Weights must have same length! x: {} != w: {}",
            x.len(),
            self.w.len()
        );

        let out: Value = self
            .w
            .iter()
            .zip(x.iter())
            .map(|(w, x)| w * x)
            .fold(Value::new(0.0), |acc, v| acc + v)
            + self.b.clone();
        if self.nonlin { out.relu() } else { out }
    }
}

impl Module for Neuron {
    fn parameters(&self) -> Vec<Value> {
        self.w
            .iter()
            .cloned()
            .chain(std::iter::once(self.b.clone()))
            .collect()
    }

    fn zero_grad(&self) {
        for val in self.parameters() {
            val.zero_grad();
        }
    }
}

// Layer class
pub struct Layer {
    pub neurons: Vec<Neuron>,
}

impl Layer {
    pub fn new(nin: u32, nout: u32, nonlin: Option<bool>) -> Self {
        assert!(nin > 0, "Input size must be greater than 0!");
        Layer {
            neurons: (0..nout).map(|_| Neuron::new(nin, nonlin)).collect(),
        }
    }

    pub fn call(&self, x: Vec<Value>) -> Vec<Value> {
        self.neurons.iter().map(|n| n.call(x.clone())).collect()
    }
}

impl Module for Layer {
    fn parameters(&self) -> Vec<Value> {
        self.neurons.iter().flat_map(|x| x.parameters()).collect()
    }

    fn zero_grad(&self) {
        for neuron in &self.neurons {
            neuron.zero_grad();
        }
    }
}

// Simple MLP class
pub struct MLP {
    pub layers: Vec<Layer>,
}

impl MLP {
    pub fn new(nin: Vec<u32>, nout: u32) -> Self {
        let layers = nin
            .windows(2)
            .map(|w| Layer::new(w[0], w[1], Some(true)))
            .chain(std::iter::once(Layer::new(nin[nin.len() - 1], nout, None)))
            .collect();

        MLP { layers: layers }
    }

    pub fn call(&self, x: Vec<Value>) -> Vec<Value> {
        let mut out = x.clone();
        for layer in &self.layers {
            out = layer.call(out);
        }

        out
    }
}

impl Module for MLP {
    fn parameters(&self) -> Vec<Value> {
        self.layers.iter().flat_map(|x| x.parameters()).collect()
    }

    fn zero_grad(&self) {
        for layer in &self.layers {
            layer.zero_grad();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neuron_create() {
        // Simple Neuron creation
        let a = Neuron::new(3, Some(true));
        assert_eq!(a.parameters().len(), 4);

        // Test that the call works
        let x = vec![Value::new(0.2), Value::new(0.52), Value::new(0.27)];
        let v = a.call(x);
        assert!(
            v.data() >= -1.0e-6,
            "Output should be ReLU() so no negative values are allowed. v: {}",
            v.data(),
        );

        // We test that grads are zeroed
        a.zero_grad();
        assert_eq!(a.parameters()[0].grad(), 0.0);
        assert_eq!(a.parameters()[3].grad(), 0.0);
    }

    #[test]
    fn test_neuron_linear() {
        let n = Neuron::new(2, Some(false));
        let x = vec![Value::new(10.0), Value::new(10.0)];
        let out = n.call(x);
        // Without ReLU, output can be negative depending on random weights
        // Just verify it produces a finite value and is not clamped
        assert!(out.data().is_finite());
    }

    #[test]
    fn test_neuron_default_nonlin() {
        let n = Neuron::new(1, None);
        assert!(!n.nonlin);
    }

    #[test]
    #[should_panic(expected = "Number of elements must be greater than 0")]
    fn test_neuron_zero_elements() {
        Neuron::new(0, None);
    }

    #[test]
    #[should_panic(expected = "Input and Weights must have same length")]
    fn test_neuron_call_mismatched_input() {
        let n = Neuron::new(3, None);
        let x = vec![Value::new(1.0), Value::new(2.0)];
        n.call(x);
    }

    #[test]
    fn test_neuron_gradient_flow() {
        let n = Neuron::new(2, Some(false));
        let x = vec![Value::new(1.0), Value::new(1.0)];
        let out = n.call(x);
        out.backward();

        let has_nonzero_grad = n.parameters().iter().any(|p| p.grad() != 0.0);
        assert!(
            has_nonzero_grad,
            "Backward should propagate gradients to neuron parameters"
        );
    }

    #[test]
    fn test_layer_create() {
        // Layer creation with several neurons
        let layer = Layer::new(3, 5, Some(true));
        let x = vec![Value::new(0.5), Value::new(0.2), Value::new(0.2)];
        let v = layer.call(x);

        assert_eq!(v.len(), 5);

        // Zeroing the gradients
        layer.zero_grad();
        assert_eq!(layer.neurons[0].w[1].grad(), 0.0);
    }

    #[test]
    fn test_layer_parameter_count() {
        let (nin, nout) = (4, 3);
        let layer = Layer::new(nin, nout, None);
        // Each neuron has nin weights + 1 bias
        let expected = (nin + 1) * nout;
        assert_eq!(layer.parameters().len(), expected as usize);
    }

    #[test]
    fn test_layer_output_length() {
        let layer = Layer::new(2, 7, None);
        let x = vec![Value::new(1.0), Value::new(2.0)];
        let out = layer.call(x);
        assert_eq!(out.len(), 7);
    }

    #[test]
    #[should_panic(expected = "Input size must be greater than 0")]
    fn test_layer_zero_nin() {
        Layer::new(0, 5, None);
    }

    #[test]
    fn test_mlp_forward() {
        let mlp = MLP::new(vec![3, 4, 2], 1);
        let x = vec![Value::new(0.5), Value::new(-0.3), Value::new(0.8)];
        let out = mlp.call(x);
        assert_eq!(out.len(), 1);
        assert!(out[0].data().is_finite());
    }

    #[test]
    fn test_mlp_parameter_count() {
        // Architecture: 3 -> 4 (ReLU) -> 2 (ReLU) -> 1 (linear)
        // Layer 0: 3*4 + 4 = 16
        // Layer 1: 4*2 + 2 = 10
        // Layer 2: 2*1 + 1 = 3
        let mlp = MLP::new(vec![3, 4, 2], 1);
        assert_eq!(mlp.parameters().len(), 16 + 10 + 3);
    }

    #[test]
    fn test_mlp_zero_grad() {
        let mlp = MLP::new(vec![2, 3], 1);
        let x = vec![Value::new(1.0), Value::new(1.0)];
        let out = mlp.call(x);

        // Sum outputs so we have a scalar to call backward on
        let loss = out.into_iter().fold(Value::new(0.0), |acc, v| acc + v);
        loss.backward();

        // Some params should have nonzero grad now
        let has_grad = mlp.parameters().iter().any(|p| p.grad() != 0.0);
        assert!(has_grad, "Backward should produce nonzero gradients");

        mlp.zero_grad();
        let all_zero = mlp.parameters().iter().all(|p| p.grad() == 0.0);
        assert!(all_zero, "zero_grad should zero all parameter gradients");
    }
}
