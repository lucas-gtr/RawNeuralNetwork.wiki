```python
class CategoricalCrossEntropy(model: Model)
```

The Categorical Cross Entropy function measures the difference between two probability distributions in multi-class classification problems.


```python
model = Model()
cce = CategoricalCrossEntropy(model)

y_pred = np.array([[0.2, 0.6, 0.1, 0.1], [0.8, 0.05, 0.1, 0.05], [0.4, 0.2, 0.3, 0.1]])
y_true = np.array([[1], [0], [2]])

loss = cce(y_pred, y_true)
cce.backward()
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

The forward method computes the Categorical Cross Entropy loss between given the predicted probabilities and true labels, and save the gradient of the loss with respect to the predicted values.

$$E = - (ln(\hat{y_k}) \quad  \text{with k the index of the true label}$$

**Parameters**

* **y_pred** (np.ndarray) : Predicted probabilities with shape `(batch_size, n_labels)`
* **y_true** (np.ndarray) : Index of true probabilities with shape `(batch_size, 1)`. The shape can also be `(batch_size)`

**Returns**

* **loss** (float) : Categorical Cross Entropy loss

**Example**

```python
model = Model()
cce = CategoricalCrossEntropy(model)

y_pred = np.array([[0.2, 0.6, 0.1, 0.1], [0.8, 0.05, 0.1, 0.05], [0.4, 0.2, 0.3, 0.1]])
y_true = np.array([[1], [0], [2]])

loss = cce.forward(y_pred, y_true)
```

***

### backward

```python
def backward(self, output_gradient: np.ndarray):
```

The backward methods performs the backward propagation throughout all the layers of the model using the gradient of the loss with respect to the predicted values. It initially normalizes the gradient by the batch size to ensure invariance.

$$\frac{\partial E}{\partial \hat{y}} = \frac{-1}{\hat{y_k}} \quad  \text{with k the index of the true label}$$

**Example**

```python
model = Model()
cce = CategoricalCrossEntropy(model)

y_pred = np.array([[0.2, 0.6, 0.1, 0.1], [0.8, 0.05, 0.1, 0.05], [0.4, 0.2, 0.3, 0.1]])
y_true = np.array([[1], [0], [2]])

loss = cce.forward(y_pred, y_true)
cce.backward()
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
cce = CategoricalCrossEntropy(model)

y_pred = np.array([[0.2, 0.6, 0.1, 0.1], [0.8, 0.05, 0.1, 0.05], [0.4, 0.2, 0.3, 0.1]])
y_true = np.array([[1], [0], [2]])

loss = cce(y_pred, y_true)
cce.backward()
```