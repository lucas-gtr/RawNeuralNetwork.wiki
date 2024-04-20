```python
class Sigmoid():
```

The Sigmoid function is a non-linear activation function that squashes input values between 0 and 1, useful in models of binary classification.

```python
sigmoid = Sigmoid()
inputs = np.random.randn(4, 1)
outputs = sigmoid(inputs)
```

**Summary**:
* [Variables](#variables)
* [Methods](#methods)
  * [forward](#forward)
  * [backward](#backward)
  * [\_\_call\_\_](#\_\_call\_\_)

## Variables

* **inputs** (np.ndarray): Inputs of the layer
* **outputs** (np.ndarray): Outputs of the layer

## Methods

### forward

```python
def forward(self, inputs: np.ndarray) -> np.ndarray:
```

The forward method computes the output of the Sigmoid layer given an input array.

$${\sigma(x)} = \dfrac{1}{1+e^{-x}}$$

#### Parameters

* **inputs** (np.ndarray) : Input array with shape *(batch_size, input_size)*

#### Returns

* **outputs** (np.ndarray) : Output array with shape *(batch_size, input_size)*

#### Example

```python
sigmoid = Sigmoid()
inputs = np.random.randn(4, 1)
outputs = sigmoid.forward(inputs)
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward method computes the gradient of the loss with respect to the inputs of the Sigmoid layer.

$${\sigma'(x)} = {\sigma(x)}*(1 - {\sigma(x)})$$

#### Parameters

* **output_gradient** (np.ndarray) : Gradient of the loss with respect to the output array, with shape `(batch_size, input_size)`

#### Returns

* **input_gradient** (np.ndarray) : Gradient of the loss with respect to the input array, with shape `(batch_size, input_size)`

#### Example

```python
sigmoid = Sigmoid()
inputs = np.random.randn(4, 1)
sigmoid(inputs)

output_gradient = np.random.randn(4, 1)
input_gradient = sigmoid.backward(output_gradient)
```

***

### \_\_call\_\_

```python
def __call__(self, X: np.ndarray) -> np.ndarray:
    return self.forward(X)
```

Enable the layer to be called directly to streamline coding. It performs the forward propagation on the layer (see [forward](#forward)) with the given input.

#### Example

```python
sigmoid = Sigmoid()
inputs = np.random.randn(4, 1)
outputs = sigmoid(inputs)
```
