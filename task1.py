import numpy as np
import matplotlib.pyplot as plt
import torch
# Task 1 - Neural Network Fundamentals
def relu(x):
    return np.maximum(0, x)
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)
print("ACTIVATION FUNCTIONS")
print("ReLU:", relu(np.array([-2, -1, 0, 1, 2])))
print("Sigmoid:", sigmoid(np.array([-2, -1, 0, 1, 2])))
result = softmax(np.array([2.0, 1.0, 0.1]))
print("Softmax:", np.round(result, 3))
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)
def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    loss = -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )
    return loss
print("\nLOSS FUNCTIONS")
actual = np.array([1, 0, 1, 0])
predicted = np.array([0.9, 0.2, 0.8, 0.1])
print("MSE:", mse(actual, predicted))
print("Cross Entropy:", cross_entropy(actual, predicted))
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

def train_network(lr):

    np.random.seed(1)
    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))
    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))
    losses = []
    for epoch in range(5000):
        hidden_input = np.dot(X, W1) + b1
        hidden_output = relu(hidden_input)

        final_input = np.dot(hidden_output, W2) + b2
        output = sigmoid(final_input)
        loss = cross_entropy(y, output)
        losses.append(loss)

        output_error = (output - y) / len(X)

        dW2 = np.dot(hidden_output.T, output_error)
        db2 = np.sum(output_error, axis=0, keepdims=True)

        hidden_error = np.dot(output_error, W2.T)
        hidden_error = hidden_error * (hidden_input > 0)
        dW1 = np.dot(X.T, hidden_error)
        db1 = np.sum(hidden_error, axis=0, keepdims=True)
     
        W1 = W1 - lr * dW1
        b1 = b1 - lr * db1

        W2 = W2 - lr * dW2
 
    hidden_input = np.dot(X, W1) + b1
    hidden_output = relu(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    output = sigmoid(final_input)

    return losses, output.flatten()
print("\nXOR NETWORK TRAINING")
loss_slow, pred_slow = train_network(0.01)
loss_normal, pred_normal = train_network(0.5)
loss_fast, pred_fast = train_network(5)

print("\nLearning rate: 0.5")
print("Final loss:", loss_normal[-1])
print("XOR predictions:", np.round(pred_normal, 2))
print("Predicted classes:", (pred_normal >= 0.5).astype(int))
print("\nLearning rate comparison")
print("LR 0.01:", loss_slow[-1])
print("LR 0.5:", loss_normal[-1])
print("LR 5:", loss_fast[-1])

plt.figure(figsize=(9, 5))
plt.plot(loss_slow, label="Learning Rate 0.01")
plt.plot(loss_normal, label="Learning Rate 0.5")
plt.plot(loss_fast, label="Learning Rate 5")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss Comparison for Different Learning Rates")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("task1_loss_curve.png")
plt.show()

print("\nGRADIENT CALCULATION")
w = 1
x = 2
b = 0
t = 10

loss = (w * x + b - t) ** 2
dw = 2 * (w * x + b - t) * x
db = 2 * (w * x + b - t)

print("Loss:", loss)
print("Gradient of w:", dw)
print("Gradient of b:", db)
print("\nPYTORCH AUTOGRAD")

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
x = torch.tensor(2.0)
t = torch.tensor(10.0)
loss = (w * x + b - t) ** 2
loss.backward()
print("Loss:", loss.item())
print("w.grad:", w.grad.item())
print("b.grad:", b.grad.item())

print("\nREGULARISATION")
print("""
1. Dropout:
Dropout randomly turns off some neurons during training.
It helps prevent overfitting.

2. Batch Normalization:
BatchNorm normalizes the values between network layers.
It makes training more stable and faster.

3. Early Stopping:
Early stopping monitors the validation loss during training.
It stops training when the model stops improving.
""")
print("Task 1 completed successfully!")