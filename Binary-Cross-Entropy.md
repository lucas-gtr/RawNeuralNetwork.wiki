```python
class BinaryCrossEntropy(model: Model)
```

The Binary Cross Entropy function measures the difference between two probability distributions. It is commonly used in neural networks for binary classification problems.

```python
model = Model()
bce = BinaryCrossEntropy(model)

y_pred = np.array([[0.2], [0.3], [0.4]])
y_true = np.array([[0], [0], [1]])

loss = bce(y_pred, y_true)
bce.backward()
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

The forward method computes the Binary Cross Entropy loss between given the predicted probabilities and true labels, and save the gradient of the loss with respect to the predicted values.

$$E = - (y * ln(\hat{y}) + (1 - y) * ln(1 - \hat{y}))$$

**Parameters**

* **y_pred** (np.ndarray) : Predicted values with shape `(batch_size, output_size)`
* **y_true** (np.ndarray) : True values with shape `(batch_size, output_size)`. If `output_size` = 1, true values shape can be `(batch_size)`

**Returns**

* **loss** (float) : Binary Cross Entropy loss

**Example**

```python
model = Model()
bce = BinaryCrossEntropy(model)

y_pred = np.array([[0.2], [0.3], [0.4]])
y_true = np.array([[0], [0], [1]])

loss = bce.forward(y_pred, y_true)
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray):
```

The backward methods performs the backward propagation throughout all the layers of the model using the gradient of the loss with respect to the predicted values. It initially normalizes the gradient by the batch size to ensure invariance.

$$\frac{\partial E}{\partial \hat{y_i}} = \frac{1}{N} \frac{-y}{\hat{y_i}} + \frac{(1 - y)}{1 - \hat{y_i}}$$

**Example**

```python
model = Model()
bce = BinaryCrossEntropy(model)

y_pred = np.array([[0.2], [0.3], [0.4]])
y_true = np.array([[0], [0], [1]])

loss = bce.forward(y_pred, y_true)
bce.backward()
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
model = Model()
bce = BinaryCrossEntropy(model)

y_pred = np.array([[0.2], [0.3], [0.4]])
y_true = np.array([[0], [0], [1]])

loss = bce.forward(y_pred, y_true)
bce.backward()
```
