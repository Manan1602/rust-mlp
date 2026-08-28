use crate::layer::Layer;
use ndarray::Array2;

pub struct Sigmoid{

}

impl Layer for Sigmoid{
    fn forward(&mut self, input: Array2<f32>) -> Array2<f32>{
        let output = input.mapv(|x| 1.0 / (1.0 + (-x).exp()));
        output
    }

    fn backward(&mut self, output_error: Array2<f32>, learning_rate: f32) -> Array2<f32>{
        let output = self.forward(output_error.clone());
        let input_error = output.clone() * (1.0 - output.clone()) * output_error;
        input_error
    }
}

impl Sigmoid {
    pub fn new() -> Self {
        Sigmoid{}
    }
}