import numpy as np

class TurboQuantMSE:
    def __init__(self, d, b, num_samples=200000, max_iter=50):
        self.d = d
        self.b = b
        self.K = 2 ** b

        # Step 1: Random rotation matrix (QR decomposition)
        A = np.random.randn(d, d)
        Q, R = np.linalg.qr(A)
        self.Pi = Q

        # Step 2: Learn optimal codebook using Lloyd–Max
        self.codebook = self._lloyd_max(num_samples, max_iter)

    # ---------------------------------------------------
    # Lloyd–Max Quantizer (MSE Optimal)
    # ---------------------------------------------------
    def _lloyd_max(self, num_samples, max_iter):
        # Approximate distribution: N(0, 1/d)
        samples = np.random.randn(num_samples) / np.sqrt(self.d)

        # Initialize centroids uniformly
        centroids = np.linspace(-1, 1, self.K)

        for _ in range(max_iter):
            # Step 1: Assign samples to nearest centroid
            distances = np.abs(samples[:, None] - centroids[None, :])
            labels = np.argmin(distances, axis=1)

            # Step 2: Update centroids (mean of assigned points)
            new_centroids = np.copy(centroids)
            for k in range(self.K):
                cluster_points = samples[labels == k]
                if len(cluster_points) > 0:
                    new_centroids[k] = np.mean(cluster_points)

            # Convergence check
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break

            centroids = new_centroids

        return np.sort(centroids)

    # ---------------------------------------------------
    # Quantization
    # ---------------------------------------------------
    def quantize(self, x):
        y = self.Pi @ x  # rotate

        # vectorized nearest centroid
        distances = np.abs(y[:, None] - self.codebook[None, :])
        idx = np.argmin(distances, axis=1)

        return idx

    # ---------------------------------------------------
    # Dequantization
    # ---------------------------------------------------
    def dequantize(self, idx):
        y_hat = self.codebook[idx]
        x_hat = self.Pi.T @ y_hat
        return x_hat

    # ---------------------------------------------------
    # MSE
    # ---------------------------------------------------
    def mse(self, x, x_hat):
        return np.mean((x - x_hat) ** 2)


# ---------------------------------------------------
# Example Usage
# ---------------------------------------------------
if __name__ == "__main__":
    d = 128
    b = 3
    model = TurboQuantMSE(d, b)

    # Generate random unit vector
    x = np.random.randn(d)
    x = x / np.linalg.norm(x)

    idx = model.quantize(x)
    x_hat = model.dequantize(idx)

    mse = model.mse(x, x_hat)

    print("Codebook:", model.codebook)
    print("MSE:", mse)
