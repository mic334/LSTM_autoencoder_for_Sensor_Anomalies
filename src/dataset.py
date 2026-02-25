import numpy as np 
import pandas as pd
import torch 
import requests
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

DATA_PATH= Path('data/data_set.csv')

def load_and_preprocess() -> pd.DataFrame:
    df=pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df=df.sort_values("timestamp").reset_index(drop=True)
    #print(df.head(2))
    df["value_norm"]= (df["value"]- df["value"].min())/(df["value"].max()- df["value"].min())
    #print(df.head(2))
    return df 

def create_sequences(data : np.ndarray, seq_len: int) -> np.ndarray :
    sequences = []
    for i in range(len(data) - seq_len) :
        sequences.append(data[i : i + seq_len])
    print(sequences)
    return np.array(sequences) 

class SensorDataset(Dataset):
    def __init__(self, sequences : np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.float32).unsqueeze(-1)
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, index):
        return self.sequences[index]

def get_dataloaders(seq_len: int = 50, train_ratio: float = 0.7, batch_size: int = 64):
    df = load_and_preprocess()
    values = df["value_norm"].values

    # Split: la prima parte è "normale", la seconda potrebbe contenere anomalie
    split = int(len(values) * train_ratio)
    train_seq = create_sequences(values[:split], seq_len)
    test_seq  = create_sequences(values[split:], seq_len)

    train_loader = DataLoader(SensorDataset(train_seq), batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(SensorDataset(test_seq),  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, df
              
     
  

