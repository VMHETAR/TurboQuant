# %%
import torch

class TurboQuantMSE:
    def __init__(self, d, b):
        self.d = d
        self.b = b
        
        # Step 1: rotation
        self.Pi = self.random_rotation_matrix(d)
        
        # Step 2: codebook
        self.codebook = self.build_codebook(b)
    # Randomly rotate a matrix 
    def random_rotation_matrix(self, d):
        A = torch.randn(d, d)
        Q, _ = torch.linalg.qr(A)
        return Q
    # A codebook built of 2^b
    def build_codebook(self, b):
        k = 2 ** b
        return torch.linspace(-1, 1, steps=k)
    #  Quantizing by multiplying Pi with x
    def quantize(self, x):
        y = self.Pi @ x
        
        dist = torch.abs(y.unsqueeze(-1) - self.codebook)
        idx = torch.argmin(dist, dim=-1)
        
        return idx
    # Dequantizing it
    def dequantize(self, idx):
        y_tilde = self.codebook[idx]
        x_tilde = self.Pi.T @ y_tilde
        return x_tilde

# %%
model = TurboQuantMSE(d=3, b=2)

# %%
x = torch.tensor([0.8, -0.2, 0.5])
idx = model.quantize(x)
