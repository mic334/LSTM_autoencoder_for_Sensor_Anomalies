# Time Series Anomaly Detection with LSTM Autoencoder

## Description
This repository contains a **PyTorch implementation of an LSTM Autoencoder** for detecting anomalies in time series data. The project preprocesses sequential sensor data, trains an LSTM-based autoencoder, computes reconstruction errors, detects anomalies, and visualizes the results.

The main workflow includes:

- Loading and normalizing time series data
- Creating sequences for LSTM input
- Defining and training an LSTM Autoencoder
- Computing reconstruction errors and thresholding anomalies
- Visualizing errors and anomalies

---

## Features

- Fully implemented **LSTM Autoencoder** for anomaly detection  
- Linear notebook version for step-by-step execution  
- Visualization of reconstruction errors and anomaly points  
- Saves trained model checkpoints for future inference  

---

## Requirements

- Python >= 3.8  
- PyTorch >= 2.0  
- NumPy  
- Pandas  
- Matplotlib  

Install the requirements using:

```bash
pip install torch numpy pandas matplotlib
