```python
class Softmax():
```

The Softmax function is a type of non-linear activation function that converts a vector of real numbers into a probability distribution over multiple classes.

```python
softmax = Softmax()
inputs = np.random.randn(4, 6)
outputs = softmax(inputs)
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

The forward method computes the output of the Softmax layer given an input array.

$$\text{Softmax}(x_i) = \dfrac{e^{x_{i}}}{\sum\limits_{j=1}^{N} e^{x_{j}}}$$

where $N$ is the number of elements in the input vector.

#### Parameters

* **inputs** (np.ndarray) : Input array with shape *(batch_size, input_size)*

#### Returns

* **outputs** (np.ndarray) : Output array with shape *(batch_size, input_size)*

#### Example

```python
softmax = Softmax()
inputs = np.random.randn(4, 6)
outputs = softmax.forward(inputs)
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward method computes the gradient of the loss with respect to the inputs of the Softmax layer.

$$\frac{\partial \text{Softmax}(x_i)}{\partial x_j} = \begin{cases}
    \text{Softmax}(x_i) * (1 - \text{Softmax}(x_i)),& \text{if } i = j\\
    -\text{Softmax}(x_i) * \text{Softmax}(x_j),              & \text{otherwise}
\end{cases}$$

By computing the gradient for each $i$ and $j$, with $I$ the identity matrix and $y$ the output of the softmax layer, we obtain :
$$\frac{\partial E}{\partial x} = (y \odot I - (y^T \cdot y)) \cdot \frac{\partial E}{\partial y}$$

#### Parameters

* **output_gradient** (np.ndarray) : Gradient of the loss with respect to the output array, with shape `(batch_size, input_size)`

#### Returns

* **input_gradient** (np.ndarray) : Gradient of the loss with respect to the input array, with shape `(batch_size, input_size)`

#### Example

```python
softmax = Softmax()
inputs = np.random.randn(4, 6)
softmax(inputs)

output_gradient = np.random.randn(4, 6)
input_gradient = softmax.backward(output_gradient)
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
softmax = Softmax()
inputs = np.random.randn(4, 6)
outputs = softmax(inputs)
```
