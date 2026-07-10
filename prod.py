import numpy as np
from OptimizedMSE import TurboQuantMSE

class TurboQuantProd:
    def __init__(self, d, b):
        self.d = d
        self.b = b

        # Step 2: Use MSE quantizer with b-1 bits
        self.mse_quant = TurboQuantMSE(d, b - 1)

        # Step 3: Random projection matrix
        self.S = np.random.randn(d, d)

    # -----------------------------
    # QUANT
    # -----------------------------
    def quantize(self, x):
        # Step 5: base quantization
        idx = self.mse_quant.quantize(x)

        # Step 6: residual
        x_mse = self.mse_quant.dequantize(idx)
        r = x - x_mse

        # Step 7: QJL (sign projection)
        Sr = self.S @ r
        qjl = np.sign(Sr)

        # Step 8: output
        gamma = np.linalg.norm(r)

        return idx, qjl, gamma

    # -----------------------------
    # DEQUANT
    # -----------------------------
    def dequantize(self, idx, qjl, gamma):
        # Step 10: base reconstruction
        x_mse = self.mse_quant.dequantize(idx)

        # Step 11: residual reconstruction
        factor = np.sqrt(np.pi / 2) / self.d
        x_qjl = factor * gamma * (self.S.T @ qjl)

        # Step 12: combine
        return x_mse + x_qjl

    # -----------------------------
    # MSE
    # -----------------------------
    def mse(self, x, x_hat):
        return np.mean((x - x_hat) ** 2)

d = 128
b = 4

model = TurboQuantProd(d, b)

# random unit vector
x = np.random.randn(d)
x = x / np.linalg.norm(x)

idx, qjl, gamma = model.quantize(x)
x_hat = model.dequantize(idx, qjl, gamma)

print("MSE:", model.mse(x, x_hat))
