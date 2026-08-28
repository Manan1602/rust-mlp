use crate::layer::Layer;
use ndarray::Array2;

pub struct LinearLayer1d{
    pub input: Option<Array2<f32>>,
    pub weights: Array2<f32>
}

impl LinearLayer1d {
    pub fn new(in_len: usize, out_len: usize) -> Self {
        LinearLayer1d{
            input: None,
            weights: Array2::ones((out_len, in_len))
        }
    }
}

impl Layer for LinearLayer1d{

    fn print_weights(&self){
        println!("{:?}", self.weights);
    }

    fn forward(&mut self, input:Array2<f32>) -> Array2<f32>{
        self.input = Some(input);
        let output = self.weights.dot(self.input.as_ref().unwrap());
        // println!("{:?}", output);
        output
    }

    fn backward(&mut self, output_error: Array2<f32>, learning_rate: f32) -> Array2<f32>{
        let input_error = self.weights.t().dot(&output_error);
        let weights_error = output_error.dot(&self.input.as_ref().unwrap().t());
        self.weights = &self.weights + &(weights_error * learning_rate);
        input_error
    }
}