import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import os

def plot_results():
    # 1. Load Data
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, '..', 'results.npz')
    
    if not os.path.exists(file_path):
        print("Error: results.npz not found. Please run train.py first.")
        return
        
    print(f"Loading results from {file_path}...")
    data = np.load(file_path)
    preds = data['preds']       # Predicted Tier (0-4)
    labels = data['labels']     # True Tier (0-4)
    embeddings = data['embeddings'] # GNN Embeddings (128-dim)
    accuracies = data['accuracies'] # Real Accuracy (0.0-1.0)
    
    # Create 'plots' folder
    plots_dir = os.path.join(current_dir, '..', 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # --- PLOT 1: Confusion Matrix ---
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(labels, preds)
    # Normalize by row (True Label) to show percentages
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=['Tier 0 (Best)', 'Tier 1', 'Tier 2', 'Tier 3', 'Tier 4'],
                yticklabels=['Tier 0 (Best)', 'Tier 1', 'Tier 2', 'Tier 3', 'Tier 4'])
    plt.xlabel('Predicted Tier')
    plt.ylabel('True Tier')
    plt.title('Confusion Matrix of Coarse-Grained Surrogate')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    print(" - Saved confusion_matrix.png")

    # --- PLOT 2: t-SNE Visualization ---
    print("Running t-SNE (this might take a moment)...")
    # We limit to 2000 points for speed and clarity
    limit = 2000
    if len(embeddings) > limit:
        indices = np.random.choice(len(embeddings), limit, replace=False)
        emb_subset = embeddings[indices]
        acc_subset = accuracies[indices]
    else:
        emb_subset = embeddings
        acc_subset = accuracies
    
    # FIX: Removed 'n_iter=1000' as it causes errors in newer sklearn versions.
    # The default is already 1000, so this changes nothing functionally.
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_results = tsne.fit_transform(emb_subset)
    
    plt.figure(figsize=(10, 8))
    # Color by Accuracy (Red=High, Blue=Low)
    scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                          c=acc_subset, cmap='coolwarm', alpha=0.7, s=15)
    plt.colorbar(scatter, label='Validation Accuracy')
    plt.title('t-SNE of Architecture Embeddings (Feature Loss Enabled)')
    plt.axis('off') # Hide axes for cleaner look
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tsne_plot.png'), dpi=300)
    plt.close()
    print(" - Saved tsne_plot.png")
    
    print(f"\nAll plots saved to: {plots_dir}")

if __name__ == "__main__":
    plot_results()