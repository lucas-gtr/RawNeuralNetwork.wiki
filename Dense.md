```python
class Dense(input_size: int, output_size: int, include_bias: bool = True,
            weights_regularizer_l1: float = 0, weights_regularizer_l2: float = 0,
            bias_regularizer_l1: float = 0, bias_regularizer_l2: float = 0)
```

A dense layer, also known as a fully connected layer, connects every neuron in one layer to every neuron in the next layer.

```python
dense_layer = Dense(2, 32)
inputs = np.random.randn(4, 2)
outputs = dense_layer(inputs)

print(outputs.shape)
> (4, 32)
```

**Summary**:
* [Parameters](#parameters)
* [Variables](#variables)
* [Methods](#methods)
  * [forward](#forward)
  * [backward](#backward)
  * [get_parameters](#get_parameters)
  * [set_parameters](#set_parameters)
  * [\_\_call\_\_](#\_\_call\_\_)


## Parameters

* **input_size** (int) : Size of the input features
* **output_size** (int) : Size of the output features
* **include_bias** (bool) : Indicates whether to include bias in the layer
* **weights_regularizer_l1** (float) : L1 regularization factor for weights
* **weights_regularizer_l2** (float) : L2 regularization factor for weights
* **bias_regularizer_l1** (float) : L1 regularization factor for bias
* **bias_regularizer_l2** (float) : L2 regularization factor for bias

## Variables

* **include_bias** (bool) : Indicates whether bias is included
* **inputs** (np.ndarray): Inputs of the layer
* **outputs** (np.ndarray): Outputs of the layer
* **weights** (np.ndarray) : Weights parameters of the layer
* **d_weights** (np.ndarray) : Gradient of the loss with respect to the weights
* **bias** (np.ndarray) : Bias parameters of the layer
* **d_bias** (np.ndarray) : Gradient of the loss with respect to the bias
* **weights_regularizer_l1** (float) : L1 regularization factor for weights
* **weights_regularizer_l2** (float) : L2 regularization factor for weights
* **bias_regularizer_l1** (float) : L1 regularization factor for bias
* **bias_regularizer_l2** (float) : L2 regularization factor for bias

## Methods

### forward

```python
def forward(self, inputs: np.ndarray) -> np.ndarray:
```

The forward method computes the output of the dense layer given an input array. If `include_bias` is set to False, the bias term is excluded from the computation.

$$y = x \cdot W + b$$

or:

$$y = x \cdot W$$ 

#### Parameters

* **inputs** (np.ndarray) : Input array with shape *(batch_size, input_size)*

#### Returns

* **outputs** (np.ndarray) : Output array with shape *(batch_size, output_size)*

#### Example

```python
dense_layer = Dense(2, 32)
inputs = np.random.randn(4, 2)
outputs = dense_layer.forward(inputs)

print(outputs.shape)
> (4, 32)
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward method saves the gradient of the loss with respect to the weights, the gradient of the loss with respect to the bias and return the gradient of the loss with respect to the inputs:

$$\frac{\partial E}{\partial W} = x^T \cdot \frac{\partial E}{\partial y}$$

$$\frac{\partial E}{\partial b} = \frac{\partial E}{\partial y}$$

$$\frac{\partial E}{\partial x} = \frac{\partial E}{\partial y} \cdot W^T$$

#### Parameters

* **output_gradient** (np.ndarray) : Gradient of the loss with respect to the output array, with shape `(batch_size, output_size)`

#### Returns

* **input_gradient** (np.ndarray) : Gradient of the loss with respect to the input array, with shape `(batch_size, input_size)`

#### Example

```python
dense_layer = Dense(2, 32)
inputs = np.random.randn(4, 2)
dense_layer.forward(inputs)
output_gradient = np.random.randn(4, 32)
input_gradient = dense_layer.backward(output_gradient)

print(dense_layer.d_weights.shape)
> (2, 32)
print(dense_layer.d_bias.shape)
> (1, 32)
print(input_gradient.shape)
> (4, 2)
```

***

### get_parameters

```python
def get_parameters(self) -> dict:
```

Return the current state of the layers with its weights and its bias (if they are included)

#### Returns

* **state_dict** (dict) : State dict with the parameters of the model. The keys of the dict are `weights` and `bias` (if included in the layer)

#### Example

```python
dense_layer = Dense(2, 4)
state_dict = dense_layer.get_parameters()
print(state_dict)
> {'weights': array([[ 0.44,  1.4 , -0.91,  0.39], [ 0.33,  0.51, -0.48,  1.36]]), 'bias': array([[0., 0., 0., 0.]])}

dense_without_bias = Dense(2, 4, include_bias=False)
state_dict_without_bias = dense_without_bias.get_parameters()
print(state_dict_without_bias)
> {'weights': array([[ 0.51, -0.15, -0.83,  2.02], [ 3.4 ,  0.92, -0.93, -0.07]])}
```

### set_parameters

```python
def set_parameters(self, state_dict):
```

Adjust the layer's current parameters using the provided dictionary.

#### Parameters

* **state_dict** (dict) : State dict with the parameters to set. The keys of the dict are `weights` and `bias` (if included in the layer)

#### Example

```python
dense_layer_1 = Dense(2, 4)
...
state_dict_1 = dense_layer_1.get_parameters()
print(state_dict_1)
> {'weights': array([[ 0.44,  1.4 , -0.91,  0.39], [ 0.33,  0.51, -0.48,  1.36]]), 'bias': array([[0.5, 0.2, 0.3, 0.4]])}

dense_layer_2 = Dense(2, 4)
current_state_dict = dense_layer_2.get_parameters()
print(current_state_dict)
> {'weights': array([[ 0.57,  1.3 , -0.95, -0.27], [-1.12, -0.86,  0.96, -0.78]]), 'bias': array([[0., 0., 0., 0.]])}

dense_layer_2.set_parameters(state_dict_1)
current_state_dict = dense_layer_2.get_parameters()
print(current_state_dict)
> {'weights': array([[ 0.44,  1.4 , -0.91,  0.39], [ 0.33,  0.51, -0.48,  1.36]]), 'bias': array([[0.5, 0.2, 0.3, 0.4]])}
```

### \_\_call\_\_

```python
def __call__(self, X: np.ndarray) -> np.ndarray:
    return self.forward(X)
```

Enable the layer to be called directly to streamline coding. It performs the forward propagation on the layer (see [forward](#forward)) with the given input.

#### Example

```python
dense_layer = Dense(2, 32)
inputs = np.random.randn(4, 2)
outputs = dense_layer(inputs)
print(outputs.shape)

> (4, 32)
```
