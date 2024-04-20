```python
class MeanAbsoluteError(model: Model)
```

The Mean Absolute Error (MAE) function computes the average of the absolute difference between predicted and true values.

```python
mae = MeanAbsoluteError()
y_pred = np.array([[0.9], [2.1], [1.7]])
y_true = np.array([[1], [2], [3]])
loss = mae(y_pred, y_true)

print(loss)
> 0.5
```

**Summary**:
* [Parameters](#parameters)
* [Variables](#variables)
* [Methods](#methods)
  * [forward](#forward)
  * [backward](#backward)
  * [\_\_call\_\_](#\_\_call\_\_)


## Parameters

* **model** (Model) : Neural Network model to perform the backward propagation

## Variables

* **d_inputs** (np.ndarray): Gradient of the loss with respect to the predicted values 
* **layers** (list): List of the layers of the model

## Methods

### forward

```python
def forward(self, inputs: np.ndarray) -> np.ndarray:
```

The forward method computes the Mean Absolute Error between predicted and true values and save the gradient of the loss with respect to the predicted values.

$$E = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y_i}|$$

**Parameters**

* **y_pred** (np.ndarray) : Predicted values with shape `(batch_size, output_size)`
* **y_true** (np.ndarray) : True values with shape `(batch_size, output_size)`

**Returns**

* **loss** (np.ndarray) : Mean Absolute Error

**Example**

```python
mae = MeanAbsoluteError()
y_pred = np.array([[0.9], [2.1], [1.7]])
y_true = np.array([[1], [2], [3]])
loss = mae.forward(y_pred, y_true)

print(loss)
> 0.5
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray) -> np.ndarray:
```

The backward methods performs the backward propagation throughout all the layers of the model using the gradient of the loss with respect to the predicted values. It initially normalizes the gradient by the batch size to ensure invariance.

$$\frac{\partial E}{\partial \hat{y_i}} = \begin{cases}
    \frac{-1}{N}, & \text{if } (y_i - \hat{y_i}) >= 0\\
    \frac{1}{N}, & \text{if } (y_i - \hat{y_i}) < 0
\end{cases}$$

**Example**

```python
mae = MeanAbsoluteError()
y_pred = np.array([[0.9], [2.1], [1.7]])
y_true = np.array([[1], [2], [3]])
loss = mae.forward(y_pred, y_true)
mae.backward()
```

***

### \_\_call\_\_

```python
def __call__(self, y_pred: np.ndarray, y_true: np.ndarray):
    return self.forward(y_pred, y_true)
```

Enable the layer to be called directly to streamline coding. It performs the forward propagation on the layer (see [forward](#forward)) with the given `y_pred` and `y_true`.

**Example**

```python
mae = MeanAbsoluteError()
y_pred = np.array([[0.9], [2.1], [1.7]])
y_true = np.array([[1], [2], [3]])
loss = mae(y_pred, y_true)

print(loss)
> 0.5
```
