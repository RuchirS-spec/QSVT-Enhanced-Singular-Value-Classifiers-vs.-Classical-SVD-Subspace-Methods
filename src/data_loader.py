import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(filepath='sonar.csv'):
    """Benchmarks checking if generic loading works."""
    try:
        df = pd.read_csv(filepath, header=None)
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        return X, y
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {filepath}")

def preprocess_for_qsvt(X, target_size=64):
    """
    Pads feature vectors to nearest power of 2 (target_size) 
    and normalizes them for Quantum Encoding.
    """
    # X is (N_samples, N_features)
    n_samples, n_features = X.shape
    
    X_pad = np.zeros((n_samples, target_size))
    X_pad[:, :n_features] = X
    
    # Normalize row-wise
    norms = np.linalg.norm(X_pad, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_pad = X_pad / norms
    
    return X_pad

def get_data_split(test_size=0.2, random_state=42):
    """
    Returns (X_train, X_test, y_train, y_test)
    Defaults to 80-20 split as requested for showcase.
    """
    X, y = load_data()
    return train_test_split(
        X, y, 
        test_size=test_size, 
        stratify=y, 
        random_state=random_state
    )

def pad_matrix_to_power_of_2(matrix, target_size=64):
    """
    Pads a (features x samples) matrix to square target_size x target_size.
    Then spectrally normalizes it (|A| <= 1).
    """
    rows, cols = matrix.shape
    norm = np.linalg.norm(matrix, 2)
    matrix_norm = matrix / norm
    
    padded = np.zeros((target_size, target_size))
    padded[:rows, :cols] = matrix_norm
    
    return padded, norm
