```python
class ReLU():
```

The ReLU (Rectified Linear Unit) function is a non-linear activation function that replaces all the negative values with 0.

```python
relu = ReLU()
inputs = np.array([[1, -2, 3], [-1, 2, -3]])
outputs = relu(inputs)

print(outputs)
> [[1 0 3]
   [0 2 0]]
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

The forward method computes the output of the ReLU layer given an input array.

$$y = \text{max}(0, x)$$

#### Parameters

* **inputs** (np.ndarray) : Input array with shape *(batch_size, input_size)*

#### Returns

* **outputs** (np.ndarray) : Output array with shape *(batch_size, input_size)*

#### Example

```python
relu = ReLU()
inputs = np.array([[1, -2, 3], [-1, 2, -3]])
outputs = relu.forward(inputs)

print(outputs)
> [[1 0 3]
   [0 2 0]]
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward method computes the gradient of the loss with respect to the inputs of the ReLU layer.

$$\frac{\partial E}{\partial x} = \begin{cases}
    \frac{\partial E}{\partial y},& \text{if } x > 0\\
    0,              & \text{otherwise}
\end{cases}$$

#### Parameters

* **output_gradient** (np.ndarray) : Gradient of the loss with respect to the output array, with shape `(batch_size, input_size)`

#### Returns

* **input_gradient** (np.ndarray) : Gradient of the loss with respect to the input array, with shape `(batch_size, input_size)`

#### Example

```python
relu = ReLU()
inputs = np.array([[1, -2, 3], [-1, 2, -3]])
relu(inputs)

output_gradient = np.array([[1, 2, 3], [4, 5, 6]])
input_gradient = relu.backward(output_gradient)

print(input_gradient)
> [[1 0 3]
   [0 5 0]]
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
relu = ReLU()
inputs = np.array([[1, -2, 3], [-1, 2, -3]])
outputs = relu(inputs)

print(outputs)
> [[1 0 3]
   [0 2 0]]
```
