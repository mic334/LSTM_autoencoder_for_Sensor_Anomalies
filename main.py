from src.dataset import get_dataloaders
from src.model import LSTMAutoencoder
from src.train import train
from src.evaluate import compute_reconstruction_errors, detect_anomalies, plot_results

DEVICE    = "cuda" if __import__("torch").cuda.is_available() else "cpu"
SEQ_LEN   = 50
EPOCHS    = 30
BATCH     = 64

if __name__ == "__main__":
    print(f"Using device: {DEVICE}")

    train_loader, test_loader, df = get_dataloaders(seq_len=SEQ_LEN, batch_size=BATCH)

    model = LSTMAutoencoder(input_size=1, hidden_size=64, num_layers=2, latent_size=16)
    print(model)

    history = train(model, train_loader, epochs=EPOCHS, device=DEVICE)

    # Calcola la soglia di anomalia sul train set (comportamento normale)
    train_errors = compute_reconstruction_errors(model, train_loader, device=DEVICE)
    threshold, _ = detect_anomalies(train_errors, threshold_percentile=99)

    # Valuta sul test set
    test_errors = compute_reconstruction_errors(model, test_loader, device=DEVICE)
    #_, anomalies = detect_anomalies(test_errors, threshold=threshold)
    anomalies = test_errors > threshold
    plot_results(test_errors, threshold, anomalies)    
