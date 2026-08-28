use ndarray::Array2;

pub trait Layer {
    fn forward(&mut self, input: Array2<f32>) -> Array2<f32>;
    fn backward(&mut self, output_error: Array2<f32>, learning_rate: f32) -> Array2<f32>;
}