import torch
import numpy as np
import pandas as pd
import os
from torch_geometric.loader import DataLoader
from dataset import NASBench201Dataset
from model import CoarseSurrogate

# --- SAFETY PATCH ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load
# --------------------

def export_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Load the K=5 results (Standard)
    model_path = os.path.join(current_dir, '..', 'results_K5.npz')
    
    if not os.path.exists(model_path):
        print("Please run the training experiment first.")
        return

    print("Loading data...")
    data = np.load(model_path)
    
    # Create DataFrame
    df = pd.DataFrame({
        'True_Tier': data['labels'],
        'Predicted_Tier': data['preds'],
        'Accuracy': data['accuracies'],
        'Embedding_X': data['embeddings'][:, 0], # First dimension of embedding
        'Embedding_Y': data['embeddings'][:, 1]  # Second dimension
    })
    
    # Add a column to check for the specific error you noticed
    # "Is it a Low Accuracy architecture predicted as Tier 0?"
    df['is_CRITICAL_ERROR'] = (df['Accuracy'] < 0.2) & (df['Predicted_Tier'] == 0)
    
    save_file = os.path.join(current_dir, '..', 'analysis_data.csv')
    df.to_csv(save_file, index=False)
    
    print(f"\nData exported to {save_file}")
    print("-" * 30)
    print("Quick Analysis:")
    print(f"Total Test Samples: {len(df)}")
    print(f"Count of Tier 4 (Acc < 0.2) predicted as Tier 0: {df['is_CRITICAL_ERROR'].sum()}")
    print("-" * 30)

if __name__ == "__main__":
    export_data()