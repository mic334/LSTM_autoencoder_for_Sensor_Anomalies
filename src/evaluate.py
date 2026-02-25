import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.model import LSTMAutoencoder


def compute_reconstruction_errors(model: LSTMAutoencoder, loader: DataLoader, device: str = "cpu") -> np.ndarray:
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            recon = model(batch)
            mse = ((recon - batch) ** 2).mean(dim=(1, 2))  # (batch,)
            errors.extend(mse.cpu().numpy())
    return np.array(errors)


def detect_anomalies(errors: np.ndarray, threshold_percentile: float = 95) -> tuple[float, np.ndarray]:
    """Soglia adattiva: tutto ciò che supera il percentile X è anomalia."""
    threshold = np.percentile(errors, threshold_percentile)
    anomalies = errors > threshold
    return threshold, anomalies


def plot_results(errors: np.ndarray, threshold: float, anomalies: np.ndarray):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(errors, label="Reconstruction Error", color="steelblue", linewidth=0.8)
    plt.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.4f})")
    plt.fill_between(range(len(errors)), errors, threshold, where=anomalies, color="red", alpha=0.3, label="Anomaly")
    plt.title("Reconstruction Error su Test Set")
    plt.xlabel("Timestep")
    plt.ylabel("MSE")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.hist(errors, bins=50, color="steelblue", edgecolor="white")
    plt.axvline(threshold, color="red", linestyle="--", label="Threshold")
    plt.title("Distribuzione degli Errori")
    plt.xlabel("MSE")
    plt.legend()

    plt.tight_layout()
    plt.savefig("data/anomaly_results.png", dpi=150)
    plt.show(block=False)
    print(f"Anomalie rilevate: {anomalies.sum()} / {len(anomalies)} ({anomalies.mean()*100:.1f}%)")