import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from dataset import NASBench201Dataset
from model import CoarseSurrogate

# --- 1. CONFIGURATION ---
BATCH_SIZE = 128
EPOCHS = 50            
LR = 0.002
K_TIERS = 3            
MARGIN = 0.1
LAMBDA = 0.1

# --- SAFETY PATCH ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load

# --- HELPER FUNCTIONS ---
def get_tier_labels(accuracies, num_tiers):
    """
    FIXED: Uses uneven percentiles to match user expectation and paper logic.
    Top Tier (0) = Top 10%
    Mid Tier (1) = Next 40% (50%-90%)
    Bot Tier (2) = Bottom 50%
    """
    if num_tiers == 3:
        # Tiers: [Bottom 50%, Next 40%, Top 10%]
        # Note: percentiles are 0, 50, 90, 100
        # But our logic iterates from Top down.
        # thresholds needs to be: [100, 90, 50, 0]
        thresholds = [100, 90, 50, 0] 
    else:
        # Fallback to linear if K is not 3
        thresholds = np.linspace(0, 100, num_tiers + 1)[::-1]
    
    tiers = np.zeros_like(accuracies, dtype=int)
    acc_percentiles = np.percentile(accuracies, thresholds)
    
    for i in range(num_tiers):
        # Identify range for this tier
        upper = acc_percentiles[i]
        lower = acc_percentiles[i+1]
        
        # Determine mask (inclusive of top for first tier, exclusive for others)
        if i == 0:
            mask = (accuracies <= upper) & (accuracies >= lower)
        else:
            mask = (accuracies < upper) & (accuracies >= lower)
            
        tiers[mask] = i
        
    return torch.tensor(tiers, dtype=torch.long)

def feature_loss_function(emb1, emb2, tier1, tier2):
    cosine_sim = nn.functional.cosine_similarity(emb1, emb2)
    is_same_tier = (tier1 == tier2).float()
    loss_same = is_same_tier * (1 - cosine_sim)
    loss_diff = (1 - is_same_tier) * torch.relu(cosine_sim + MARGIN * torch.abs(tier1 - tier2).float())
    return (loss_same + loss_diff).mean()

def run_pipeline():
    # ---------------------------------------------------------
    # PART 1: TRAIN THE MODEL (K=3)
    # ---------------------------------------------------------
    print(f"\n[1/3] Training Surrogate Model with K={K_TIERS} tiers...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', "NAS-Bench-201-v1_0-e61699.pth")
    
    full_ds = NASBench201Dataset(data_path, split='train', train_ratio=0.8)
    test_ds = NASBench201Dataset(data_path, split='test', train_ratio=0.8)
    
    # Materialize data
    train_data = [d for d in full_ds]
    test_data = [d for d in test_ds]
    
    # Assign Tiers
    train_accs = np.array([d.y.item() for d in train_data])
    test_accs = np.array([d.y.item() for d in test_data])

    train_tiers = get_tier_labels(train_accs, K_TIERS)
    test_tiers = get_tier_labels(test_accs, K_TIERS)
    
    # Print Tier Stats to verify 10% split
    unique, counts = np.unique(train_tiers, return_counts=True)
    print("\nTraining Data Tier Distribution:")
    for u, c in zip(unique, counts):
        print(f" Tier {u}: {c} ({c/len(train_tiers)*100:.1f}%)")

    for i, d in enumerate(train_data): d.tier = train_tiers[i]
    for i, d in enumerate(test_data): d.tier = test_tiers[i]
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    model = CoarseSurrogate(num_tiers=K_TIERS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in tqdm(range(EPOCHS), desc="Training"):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, embeddings = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            loss_cls = criterion(logits, batch.tier)
            half = len(batch.tier) // 2
            loss_feat = 0.0
            if half > 0:
                loss_feat = feature_loss_function(embeddings[:half], embeddings[half:2*half], 
                                                batch.tier[:half], batch.tier[half:2*half])
            loss = loss_cls + LAMBDA * loss_feat
            loss.backward()
            optimizer.step()
        scheduler.step()

    # ---------------------------------------------------------
    # PART 2: GENERATE RESULTS
    # ---------------------------------------------------------
    print("\n[2/3] Generating Inference Data...")
    model.eval()
    all_preds, all_labels, all_embs, all_accs = [], [], [], []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits, emb = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            all_labels.append(batch.tier.cpu().numpy())
            all_embs.append(emb.cpu().numpy())
            all_accs.append(batch.y.cpu().numpy())
            
    embeddings = np.concatenate(all_embs)
    accuracies = np.concatenate(all_accs)
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    
    # Calculate Ground Truth Ranking
    sorted_indices = np.argsort(accuracies)[::-1]
    ranks = np.empty_like(sorted_indices)
    ranks[sorted_indices] = np.arange(1, len(accuracies) + 1)
    
    df = pd.DataFrame({
        'True_Tier': labels,
        'Predicted_Tier': preds,
        'Accuracy': accuracies,
        'Ground_Truth_Ranking': ranks
    })

    # ---------------------------------------------------------
    # PART 3: PLOT EXACT REPLICAS & SAVE PLOTTED DATA
    # ---------------------------------------------------------
    print("\n[3/3] Generating Plots...")
    plots_dir = os.path.join(current_dir, '..', 'plots_final')
    os.makedirs(plots_dir, exist_ok=True)
    
    # --- Confusion Matrix ---
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar=True)
    plt.xlabel('Predicted Tier')
    plt.ylabel('True Tier')
    plt.title(f'Confusion Matrix (K={K_TIERS})')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'final_confusion_matrix.png'), dpi=300)
    plt.close()

    # --- t-SNE Setup (FIXED FOR CIRCULAR BLOB) ---
    # 1. init='random': Creates circular blob instead of elongated PCA shape
    # 2. metric='cosine': Matches the loss function geometry
    tsne = TSNE(n_components=2, 
                perplexity=40,    # Standard range for blob visuals
                init='random',    # KEY FIX for circular shape
                metric='cosine',  # KEY FIX for matching embeddings
                random_state=42, 
                learning_rate='auto')
    
    limit = 2500
    if len(df) > limit:
        df_sub = df.sample(n=limit, random_state=42)
        emb_sub = embeddings[df_sub.index]
    else:
        df_sub = df.copy()
        emb_sub = embeddings
    
    df_sub = df_sub.reset_index(drop=True) 
    
    print("Running t-SNE (this might take a moment)...")
    tsne_res = tsne.fit_transform(emb_sub)
    
    df_sub['tSNE_1'] = tsne_res[:, 0]
    df_sub['tSNE_2'] = tsne_res[:, 1]
    
    # Save CSV
    plot_data_path = os.path.join(current_dir, '..', 'final_tsne_points.csv')
    df_sub.to_csv(plot_data_path, index=False)

    # PLOT A: Colored by Ground Truth Ranking
    plt.figure(figsize=(7, 6))
    plt.scatter(tsne_res[:, 0], tsne_res[:, 1], c=df_sub['Ground_Truth_Ranking'], 
                cmap='Spectral', s=15, alpha=0.8)
    
    cbar = plt.colorbar()
    cbar.set_label('Ground Truth Ranking')
    cbar.ax.invert_yaxis() 
    
    plt.title('t-SNE Colored by Ranking')
    # Remove ticks for cleaner "blob" look similar to paper
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'final_tsne_ranking.png'), dpi=300)
    plt.close()

    # PLOT B: Colored by Predicted Tier
    plt.figure(figsize=(7, 6))
    # Colors: Tier 0 (Best)=Red, Tier 1=Orange, Tier 2=Black (Matches Fig 5e/f)
    colors = {0: 'red', 1: 'orange', 2: 'black'}
    
    # Plot in reverse order so Red (Tier 0) is on top
    for t in [2, 1, 0]:
        mask = df_sub['Predicted_Tier'] == t
        plt.scatter(tsne_res[mask, 0], tsne_res[mask, 1], 
                    c=colors[t], label=f'Tier {t}', s=15, alpha=0.7)
        
    plt.legend(loc='upper right')
    plt.title('t-SNE Colored by Tier (K=3)')
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'final_tsne_tiers.png'), dpi=300)
    plt.close()
    
    print(f"\nSUCCESS! Plots generated in: {plots_dir}")

if __name__ == "__main__":
    run_pipeline()