import numpy as np
import pandas as pd
import os

def save_csv():
    # 1. Load the latest K=5 results
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, '..', 'results_K5.npz')
    
    if not os.path.exists(file_path):
        print("Error: results_K5.npz not found.")
        return

    print(f"Loading data from {file_path}...")
    data = np.load(file_path)
    
    # 2. Create DataFrame
    # We save the raw 128-dim embeddings so we can re-run t-SNE with different settings
    # without re-training the model.
    df = pd.DataFrame()
    df['True_Tier'] = data['labels']
    df['Predicted_Tier'] = data['preds']
    df['Accuracy'] = data['accuracies']
    
    # Save embeddings as a single column of strings (easier to handle than 128 columns)
    # or save them in a separate .npy file. Here we save metadata to CSV.
    csv_path = os.path.join(current_dir, '..', 'visualization_data.csv')
    df.to_csv(csv_path, index=False)
    
    # Save embeddings separately to keep CSV light
    emb_path = os.path.join(current_dir, '..', 'visualization_embeddings.npy')
    np.save(emb_path, data['embeddings'])
    
    print(f"Metadata saved to: {csv_path}")
    print(f"Embeddings saved to: {emb_path}")

if __name__ == "__main__":
    save_csv()