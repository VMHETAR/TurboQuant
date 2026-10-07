import torch
import torch.nn as nn
import torch.optim as optim
from Algorithm import TurboQuantMSE

class FNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, b=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.quantizer = TurboQuantMSE(d=hidden_dim, b=b)

    def quantize_batch(self, x):
        return torch.stack([
            self.quantizer.dequantize(self.quantizer.quantize(x_i))
            for x_i in x
        ])

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.quantize_batch(x)

        x = torch.relu(self.fc2(x))
        x = self.quantize_batch(x)

        x = self.fc3(x)
        return x

class FNN_Normal(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train_model(model, data, targets, epochs=10, lr=0.01):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
bits_list = []
errors = []

input_dim = 5
hidden_dim = 10
output_dim = 1
batch_size = 32

data = torch.randn(batch_size, input_dim)
targets = torch.randn(batch_size, output_dim)

model_normal = FNN_Normal(input_dim, hidden_dim, output_dim)
train_model(model_normal, data, targets)

model_normal.eval()
with torch.no_grad():
    y_normal = model_normal(data)

print("\n--- Quantization Results ---")

for b in [1, 2, 3, 4]:
    model_quantized = FNN(input_dim, hidden_dim, output_dim, b=b)

    model_quantized.load_state_dict(model_normal.state_dict())

    model_quantized.eval()
    with torch.no_grad():
        y_quantized = model_quantized(data)
    error = torch.mean((y_normal - y_quantized) ** 2)
    bits_list.append(b)
    errors.append(error.item())

    print(f"b = {b} → Output Difference = {error.item():.6f}")

import matplotlib.pyplot as plt

plt.figure()

plt.plot(bits_list, errors, marker='o')

plt.xlabel("Bit-width (b)")
plt.ylabel("Output Difference (MSE)")
plt.title("Effect of Quantization on Neural Network Output")

plt.grid()
plt.show()