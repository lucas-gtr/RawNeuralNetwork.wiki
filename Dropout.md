```
class Dropout():
```

The Dropout function is a technique used for regularization during training, particularly in neural networks. It helps prevent overfitting by randomly dropping (setting to zero) a proportion of input units (or features) during the forward pass. We also need to scale our data to maintain the overall magnitude of activations, ensuring that the neural network remains stable and consistent across different layers.

```python
dropout = Dropout(0.2)
inputs = np.arange(10)
outputs = dropout(inputs)

print(outputs)
> [ 0.   1.25  2.5   3.75  5.   6.25  7.5   0.   10.   11.25]
```

**Summary**:
* [Parameters](#parameters)
* [Variables](#variables)
* [Methods](#methods)
  * [forward](#forward)
  * [backward](#backward)
  * [\_\_call\_\_](#\_\_call\_\_)

## Parameters

* **dropout_rate** (float): Proportion of the input layer to drop (must be bewtween 0 and 1)

## Variables

* **inputs** (np.ndarray): Inputs of the layer
* **outputs** (np.ndarray): Outputs of the layer
* **mask** (np.ndarray): Mask used for dropout regularization
* **is_active** (bool): Indicates whether dropout is active or not

## Methods

### forward

```python
def forward(self, inputs: np.ndarray) -> np.ndarray:
```

The forward method computes the output of the Dropout layer given an input array. During training, it randomly sets a fraction of input units to zero based on the dropout rate and scale up the other input units. The forward propagation is done only if `is_active` is True, the dropout layer must be enable only during training and must be disable otherwise.

$$y = \begin{cases}
    0,& \text{with probability of r}\\
    \frac{x}{\(1 - r)},  & \text{otherwise}
\end{cases}$$

#### Parameters

* **inputs** (np.ndarray) : Input array with shape *(batch_size, input_size)*

#### Returns

* **outputs** (np.ndarray) : Output array with shape *(batch_size, input_size)*

#### Example

```python
dropout = Dropout(0.2)
inputs = np.arange(10)
dropout.is_active = False
outputs = dropout(inputs)
print(outputs)
> [0 1 2 3 4 5 6 7 8 9]

dropout.is_active = True
outputs = dropout(inputs)
print(outputs)
> [ 0.   1.25  2.5   3.75  5.   6.25  7.5   0.   10.   11.25]
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward method computes the gradient of the loss with respect to the inputs of the Dropout layer.

$$\frac{\partial E}{\partial x} = \begin{cases}
    0,& \text{if }x = 0\\
    \frac{\partial E}{\partial y} * \frac{x}{\(1 - r)},  & \text{otherwise}
\end{cases}$$

#### Parameters

* **output_gradient** (np.ndarray) : Gradient of the loss with respect to the output array, with shape `(batch_size, input_size)`

#### Returns

* **input_gradient** (np.ndarray) : Gradient of the loss with respect to the input array, with shape `(batch_size, input_size)`

#### Example

```python
dropout = Dropout(0.2)
inputs = np.arange(10)
outputs = dropout.forward(inputs)
print(outputs)
> [ 0.    1.25  2.5   3.75  5.    6.25  7.5   0.   10.   11.25]

output_gradient = np.arange(0, 20, 2)
input_gradient = dropout.backward(output_gradient)
print(input_gradient)
> [ 0.   2.5  5.   7.5 10.  12.5 15.   0.  20.  22.5]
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
dropout = Dropout(0.2)
inputs = np.arange(10)
outputs = dropout(inputs)

print(outputs)
> [ 0.   1.25  2.5   3.75  5.   6.25  7.5   0.   10.   11.25]
```