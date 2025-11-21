import numpy as np

def linear(x):
    return x

def linear_derivative(x):
    return 1

inputs = np.array([0, 1, 2, 3, 4])
outputs = np.array([0, 2, 4, 6, 8])

np.random.seed(1)
weight = np.random.uniform()
bias = np.random.uniform()

print("initial weight", weight)
print("initial bias", bias)

lr = 0.01 #learning rate
epochs = 10000 # how many times it reads the test data over

for epoch in range(epochs):
    for x, y_true in zip(inputs, outputs):
        y_pred = linear(weight * x + bias)

        error = y_true - y_pred

        weight += lr * error * linear_derivative(y_pred) * x
        bias += lr * error * linear_derivative(y_pred)
    if (epoch + 1) % 200 == 0:
        loss = np.mean((outputs - (weight * inputs + bias))**2)
        print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

print("\nTrained weight:", weight)
print("Trained bias", bias)

test_input = 5
predicted_output = linear(weight * test_input + bias)
print(f"input: {test_input}, Predicted Output: {predicted_output:.2f}")



