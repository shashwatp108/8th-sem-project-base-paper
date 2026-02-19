import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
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

# --- UPDATED CONFIGURATION FOR PAPER REPRODUCTION ---
BATCH_SIZE = 128
EPOCHS = 150         # Increased from 50 to 150
LR = 0.002           # Slightly higher initial LR
MARGIN = 0.1
LAMBDA = 0.1

def get_tier_labels(accuracies, num_tiers):
    thresholds = np.linspace(0, 100, num_tiers + 1)[::-1]
    tiers = np.zeros_like(accuracies, dtype=int)
    acc_percentiles = np.percentile(accuracies, thresholds)
    for i in range(num_tiers):
        mask = (accuracies <= acc_percentiles[i]) & (accuracies > acc_percentiles[i+1])
        tiers[mask] = i
    return torch.tensor(tiers, dtype=torch.long)

def feature_loss_function(emb1, emb2, tier1, tier2):
    cosine_sim = nn.functional.cosine_similarity(emb1, emb2)
    is_same_tier = (tier1 == tier2).float()
    loss_same = is_same_tier * (1 - cosine_sim)
    tier_diff = torch.abs(tier1 - tier2).float()
    margin_target = MARGIN * tier_diff
    loss_diff = (1 - is_same_tier) * torch.relu(cosine_sim + margin_target)
    return (loss_same + loss_diff).mean()

def train_for_k(k_tiers):
    print(f"\n>>> TRAINING K={k_tiers} (High Fidelity Mode)")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "NAS-Bench-201-v1_0-e61699.pth"
    data_path = os.path.join(current_dir, '..', 'data', file_name)
    
    full_ds = NASBench201Dataset(data_path, split='train', train_ratio=0.8)
    test_ds = NASBench201Dataset(data_path, split='test', train_ratio=0.8)
    
    train_data = [d for d in full_ds]
    test_data = [d for d in test_ds]
    
    train_tiers = get_tier_labels(np.array([d.y.item() for d in train_data]), k_tiers)
    test_tiers = get_tier_labels(np.array([d.y.item() for d in test_data]), k_tiers)
    
    for i, d in enumerate(train_data): d.tier = train_tiers[i]
    for i, d in enumerate(test_data): d.tier = test_tiers[i]
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    model = CoarseSurrogate(num_tiers=k_tiers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # --- NEW: SCHEDULER ---
    # Decays LR to 0 over the course of training. Critical for high accuracy.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    criterion_cls = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, embeddings = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            loss_cls = criterion_cls(logits, batch.tier)
            half = len(batch.tier) // 2
            loss_feat = 0.0
            if half > 0:
                loss_feat = feature_loss_function(embeddings[:half], embeddings[half:2*half], 
                                                batch.tier[:half], batch.tier[half:2*half])
                
            loss = loss_cls + LAMBDA * loss_feat
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step() # Update LR
        
        if (epoch+1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f}")

    # Evaluation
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
            
    save_path = os.path.join(current_dir, '..', f'results_K{k_tiers}.npz')
    np.savez(save_path, 
             preds=np.concatenate(all_preds), 
             labels=np.concatenate(all_labels), 
             embeddings=np.concatenate(all_embs), 
             accuracies=np.concatenate(all_accs))
    print(f"Finished K={k_tiers}")

if __name__ == "__main__":
    # You can comment out K=4 and K=6 if you only want to fix the K=5 plot quickly
    for k in [2, 3, 4, 5, 6]:
        train_for_k(k)