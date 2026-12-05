from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent.parent / "fmi-anomaly-detection-2026-2027" / "data.csv"


class Data:
    def __init__(self, path=DATA_PATH):
        df = pd.read_csv(path, index_col="id")
        self.ids = df.index.to_numpy()
        self.features = df.columns.tolist()
        self.X = df.to_numpy()

    def pca(self, n):
        """Return the data projected on the top n components, and their variance share."""
        X = self.X - self.X.mean(axis=0)

        # eigenvectors of the covariance matrix, largest variance first
        values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
        Z = X @ vectors[:, ::-1][:, :n]
        return Z, values[::-1][:n] / values.sum()

    def plot(self, dims=2):
        """Scatter the points in 2D or 3D PCA space."""
        Z, explained = self.pca(dims)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(projection="3d" if dims == 3 else None)
        ax.scatter(*Z.T, s=1, alpha=0.1)
        ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
        ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
        if dims == 3:
            ax.set_zlabel(f"PC3 ({explained[2]:.1%})")
        ax.set_title(f"{len(Z)} points, {explained.sum():.1%} of variance shown")
        plt.show()


if __name__ == "__main__":
    Data().plot(dims=2)
