import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import os

def plot_confusion_matrix(k_tiers, preds, labels, plots_dir):
    """Generates Confusion Matrix for a specific K (Matches Fig 7)"""
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(6, 5))
    
    # Paper uses a simple blue heatmap
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar=True,
                xticklabels=[f'Tier {i}' for i in range(k_tiers)],
                yticklabels=[f'Tier {i}' for i in range(k_tiers)])
    
    plt.xlabel('Predicted Tier')
    plt.ylabel('True Tier')
    plt.title(f'Confusion Matrix (K={k_tiers})')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f'confusion_matrix_K{k_tiers}.png'), dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix for K={k_tiers}")

def plot_tsne(embeddings, accuracies, preds, plots_dir):
    """Generates the 2 t-SNE plots (Matches Fig 5d and 5f)"""
    print("Running t-SNE on K=5 results...")
    
    # Limit points for speed/clarity
    limit = 2000
    if len(embeddings) > limit:
        idx = np.random.choice(len(embeddings), limit, replace=False)
        emb_sub = embeddings[idx]
        acc_sub = accuracies[idx]
        pred_sub = preds[idx]
    else:
        emb_sub, acc_sub, pred_sub = embeddings, accuracies, preds
        
    # Run t-SNE ONCE so both plots share the same geometry
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    tsne_2d = tsne.fit_transform(emb_sub)
    
    # --- PLOT 1: Validation Accuracy (Paper Fig 5d) ---
    plt.figure(figsize=(10, 8))
    # Paper uses Red=High, Blue=Low. We use 'Spectral' or 'RdYlBu' reversed.
    plt.scatter(tsne_2d[:, 0], tsne_2d[:, 1], c=acc_sub, cmap='Spectral_r', alpha=0.8, s=20)
    cbar = plt.colorbar()
    cbar.set_label('Validation Accuracy')
    plt.title('t-SNE Colored by Accuracy (Red=Best)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tsne_accuracy.png'), dpi=300)
    plt.close()
    print("Saved t-SNE (Accuracy)")
    
    # --- PLOT 2: Predicted Tier (Paper Fig 5f) ---
    plt.figure(figsize=(10, 8))
    # Discrete colors: Tier 0 (Best) -> Red, Tier 4 (Worst) -> Black/Blue
    # We create a custom color map for 5 tiers
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#000000'] # Red, Orange, Green, Blue, Black
    
    for tier in range(5):
        mask = (pred_sub == tier)
        plt.scatter(tsne_2d[mask, 0], tsne_2d[mask, 1], 
                    c=colors[tier], label=f'Tier {tier}', alpha=0.6, s=20)
        
    plt.legend(title="Predicted Tier")
    plt.title('t-SNE Colored by Predicted Tier')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tsne_tiers.png'), dpi=300)
    plt.close()
    print("Saved t-SNE (Tiers)")

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    plots_dir = os.path.join(current_dir, '..', 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Process Confusion Matrices for all K
    for k in [2, 3, 4, 5, 6]:
        file_path = os.path.join(current_dir, '..', f'results_K{k}.npz')
        if os.path.exists(file_path):
            data = np.load(file_path)
            plot_confusion_matrix(k, data['preds'], data['labels'], plots_dir)
            
            # 2. Use K=5 for the t-SNE plots (Standard)
            if k == 5:
                plot_tsne(data['embeddings'], data['accuracies'], data['preds'], plots_dir)
        else:
            print(f"Warning: Results for K={k} not found. Run training script first.")

if __name__ == "__main__":
    main()