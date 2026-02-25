import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """
    Autoencoder LSTM:
    - Encoder: comprime la sequenza in un vettore latente
    - Decoder: ricostruisce la sequenza originale
    L'anomaly score è l'errore di ricostruzione (MSE).
    """

    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, latent_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.encoder_fc = nn.Linear(hidden_size, latent_size)

        # Decoder
        self.decoder_fc   = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_fc = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        batch_size, seq_len, _ = x.shape

        # --- Encode ---
        _, (h_n, _) = self.encoder_lstm(x)
        # Prende l'hidden state dell'ultimo layer
        latent = self.encoder_fc(h_n[-1])          # (batch, latent_size)

        # --- Decode ---
        dec_input = self.decoder_fc(latent)         # (batch, hidden_size)
        # Ripete il vettore latente per ogni timestep
        dec_input = dec_input.unsqueeze(1).repeat(1, seq_len, 1)  # (batch, seq_len, hidden_size)
        dec_out, _ = self.decoder_lstm(dec_input)
        reconstruction = self.output_fc(dec_out)    # (batch, seq_len, input_size)

        return reconstruction