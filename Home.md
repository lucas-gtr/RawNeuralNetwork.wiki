In this wiki, you'll find detailed explanations covering different types of trainable layers, activation functions, loss functions, optimizers, regularization techniques, and normalization methods commonly used in neural network design and training. Each page demonstrates how class functions, providing insights into their roles and functionalities in neural network architecture and training processes.

**Summary**:
* [Trainable layers](#trainable-layers)
* [Activation functions layers](#activation-functions)
* [Loss functions](#loss-functions)
* [Optimizers](#optimizers)
* [Regularization](#regularization)
* [Normalization](#normalization)

## Trainable layers

Trainable layers are the building blocks of neural networks that contain parameters (weights and biases) which are adjusted during the training process. These layers are responsible for transforming input data into meaningful representations through mathematical operations.

| Layer | Description |
|------------|------------|
| [Dense](Dense)   | A dense layer, also known as a fully connected layer, connects every neuron in one layer to every neuron in the next layer. |
| Embedding    | _Not available yet..._    |
| Conv2D    | _Not available yet..._    |

## Activation functions

Activation functions introduce non-linearity into neural networks, allowing them to learn complex patterns and relationships in data. These functions operate on the output of each neuron.

| Function | Description |
|-----------|-----------|
| [ReLU](ReLU)   | Rectified Linear Unit, an activation function that outputs the input if it is positive, otherwise outputs zero. |
| [Softmax](Softmax)   | Softmax function normalizes the output of a network into a probability distribution over predicted classes, often used in classification tasks. |
| [Sigmoid](Sigmoid)   | Sigmoid function squashes the input values between 0 and 1, commonly used for binary classification tasks. |
| TanH   | _Not available yet..._ |
| Leaky ReLU   | _Not available yet..._ |
| ELU   | _Not available yet..._ |
| SELU   | _Not available yet..._ |

## Loss functions

Loss functions quantify the difference between the predicted output of a neural network and the actual target values during training. They serve as a measure of the model's performance, guiding the optimization process to minimize this difference.

| Function  | Description |
|-----------|-----------|
| [Mean Squared Error](Mean-Squared-Error) | Measures the average squared difference between predictions and ground truth, commonly used in regression tasks. |
| [Mean Absolute Error](Mean-Absolute-Error) | Computes the average absolute difference between predictions and ground truth. |
| [Binary Cross Entropy](Binary-Cross-Entropy) | Measures the binary classification loss between true labels and predicted probabilities. |
| [Categorical Cross Entropy](Categorical-Cross-Entropy) | Calculates the cross-entropy loss between true labels and predicted probabilities for multi-class classification tasks. |
| NLL Loss | _Not available yet..._ |
| Weighted Cross Entropy | _Not available yet..._ |
| Huber Loss | _Not available yet..._ |

## Optimizers

Optimizers are algorithms used to minimize the loss function by adjusting the parameters of the neural network during training. They determine how the model parameters are updated in response to the gradients of the loss function with respect to those parameters. 

| Optimizer | Description |
|-----------|-----------|
| SGD | Stochastic Gradient Descent, an optimization algorithm that updates model parameters iteratively to minimize the loss function. It can incorporate momentum, a technique that accelerates convergence by accumulating a fraction of past gradients to determine the direction of updates. |
| RMSProp | Root Mean Square Propagation, an adaptive learning rate optimization algorithm that divides the learning rate by the exponentially decaying average of squared gradients. |
| Adagrad | Adaptive Gradient Algorithm, adjusts the learning rate for each parameter based on the historical gradients, performing larger updates for infrequent parameters. |
| Adam | Adaptive Moment Estimation, a popular optimization algorithm that combines the advantages of both RMSProp and momentum, often used for training deep neural networks. |

## Regularization

Regularization techniques are used to prevent overfitting in neural networks, which occurs when a model learns to memorize the training data rather than generalize to unseen data. Regularization methods introduce additional constraints or penalties on the model parameters during training.

| Regularization | Description |
|-----------|-----------|
| [Dropout](Dropout) | A regularization technique where randomly selected neurons are ignored during training to prevent overfitting. |
| L1 Regularization | _Not available yet..._ |
| L2 Regularization | _Not available yet..._ |

## Normalization

Normalization techniques adjust the scale and distribution of input data or intermediate activations within a neural network. They help improve the stability and convergence of the training process by ensuring that the data fed into the network falls within a certain range.

| Layer      | Description |
|------------|------------|
| LayerNorm | _Not available yet..._ |
| InstanceNorm | _Not available yet..._ |
| BatchNorm | _Not available yet..._ |
| GroupNorm | _Not available yet..._ |
