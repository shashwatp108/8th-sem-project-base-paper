import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os

def plot_paper_style():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(current_dir, '..', 'visualization_data.csv')
    emb_path = os.path.join(current_dir, '..', 'visualization_embeddings.npy')
    plots_dir = os.path.join(current_dir, '..', 'plots_paper_style')
    os.makedirs(plots_dir, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_csv(csv_path)
    embeddings = np.load(emb_path)
    
    # 1. Run t-SNE with "Paper-Like" Settings
    # High perplexity + PCA init = Circular/Global structure (matches Fig 5d)
    print("Running t-SNE (Paper Style)...")
    
    # Use all points (or a large subset) to get the dense "blob" look
    limit = 5000 
    if len(df) > limit:
        indices = np.random.choice(len(df), limit, replace=False)
        df_sub = df.iloc[indices].reset_index(drop=True)
        emb_sub = embeddings[indices]
    else:
        df_sub = df
        emb_sub = embeddings

    # CRITICAL SETTINGS FOR "BLOB" SHAPE:
    tsne = TSNE(n_components=2, 
                perplexity=100,      # Higher = more circular/global
                init='pca',         # PCA init = rounder shape
                learning_rate='auto',
                random_state=42)
    tsne_results = tsne.fit_transform(emb_sub)
    
    # --- PLOT 1: Validation Accuracy (Paper Fig 5d) ---
    plt.figure(figsize=(8, 8))
    # Paper uses a rainbow-like gradient: Purple(low) -> Green -> Yellow -> Red(optimal)
    # 'viridis' or 'plasma' is close, but 'nipy_spectral' is often used in these papers.
    plt.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                c=df_sub['Accuracy'], cmap='nipy_spectral', s=10, alpha=0.7)
    
    # Highlight the "Optimal" points (Top 1%) with Red Stars
    optimal_mask = df_sub['Accuracy'] > df_sub['Accuracy'].quantile(0.99)
    plt.scatter(tsne_results[optimal_mask, 0], tsne_results[optimal_mask, 1],
                c='red', marker='*', s=100, label='Optimal', edgecolors='white')

    plt.title('t-SNE Colored by Accuracy (Paper Style)')
    plt.axis('off')
    plt.colorbar(label='Validation Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tsne_paper_accuracy.png'), dpi=300)
    plt.close()
    print("- Saved tsne_paper_accuracy.png")

    # --- PLOT 2: Predicted Tiers (Paper Fig 5f) ---
    plt.figure(figsize=(8, 8))
    
    # Define colors manually to match paper
    # Tier 0 (Best) -> Red
    # Tier 1 -> Orange/Yellow
    # Tier 2 -> Black/Grey
    # (The paper Fig 5f has Red, Yellow, and Black regions)
    
    colors = {
        0: '#FF0000', # Red (Tier 1 in paper)
        1: '#FFA500', # Orange (Tier 2)
        2: '#FFFF00', # Yellow
        3: '#808080', # Grey
        4: '#000000'  # Black (Tier 3 in paper)
    }
    
    # Plot layers from bottom (Tier 4) to top (Tier 0) to separate them
    for tier in [4, 3, 2, 1, 0]:
        mask = df_sub['Predicted_Tier'] == tier
        if mask.sum() > 0:
            plt.scatter(tsne_results[mask, 0], tsne_results[mask, 1], 
                        c=colors.get(tier, 'blue'), 
                        s=15, alpha=0.6, label=f'Tier {tier}')

    # Add Stars for Optimal again
    plt.scatter(tsne_results[optimal_mask, 0], tsne_results[optimal_mask, 1],
                c='red', marker='*', s=120, edgecolors='white', label='Optimal')

    plt.legend(title="Predicted Tier")
    plt.title('t-SNE Colored by Tier (Paper Style)')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'tsne_paper_tiers.png'), dpi=300)
    plt.close()
    print("- Saved tsne_paper_tiers.png")

if __name__ == "__main__":
    plot_paper_style()