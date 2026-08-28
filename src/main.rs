use std::println;

use ndarray::Array2;

use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;

mod layer;
mod linear_layer;
mod activations;

use layer::Layer;
use linear_layer::LinearLayer1d;
use activations::Sigmoid;



struct Mlp{
    pub layers: Vec<Box<dyn Layer>>
}

impl Mlp{

    pub fn new() -> Mlp{
        Mlp{
            layers: Vec::new()
        }
    }

    pub fn add<L: Layer + 'static>(&mut self, layer: L){
        self.layers.push(Box::new(layer));
    }
    
    pub fn forward(&mut self, input: Array2<f32>) -> Array2<f32>{
        let mut output = input;
        for layer in &mut self.layers{
            output = layer.forward(output);
        }
        output
    }

    pub fn backward(&mut self, output_error: Array2<f32>, learning_rate: f32){
        let mut error = output_error;
        for layer in self.layers.iter_mut().rev(){
            error = layer.backward(error, learning_rate);
            // error = layer.backward(error, learning_rate);
        }
    }

}


fn main(){
    println!("hello world");
    // let layer = Layer1d::new(5, 3);
    // layer.print_weights();
    let input = Array2::random((10, 1), Uniform::new(0.0, 10.0));
    let expected_output: Array2<f32> = Array2::from_shape_vec((2, 1), vec![27.0, 34.0]).unwrap();
    let mut mlp = Mlp::new();
    // mlp.add(Layer1d::new(20,5));
    mlp.add(LinearLayer1d::new(10,5));
    mlp.add(Sigmoid::new());
    mlp.add(LinearLayer1d::new(5,2));
    println!("Input: {:?}", input);
    let epochs = 40;
    for epoch in 0..epochs {
        let output = mlp.forward(input.clone());
        println!("------------------------------------");
        println!("Epoch {}", epoch + 1);
        println!("output {:?}",output);
        let error = &expected_output - &output;
        
        println!("error {:?}", error);
        mlp.backward(error, 0.00004);
        println!("------------------------------------");
    }

}