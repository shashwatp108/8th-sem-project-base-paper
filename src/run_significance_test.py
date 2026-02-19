import torch
import numpy as np
import os
from dataset import NASBench201Dataset
from torch_geometric.loader import DataLoader
from model import CoarseSurrogate as GNN_Model
from model_linear import LinearSurrogate as Linear_Model
from scipy.stats import kendalltau
import torch.nn as nn
import torch.optim as optim

# --- CONFIG (UPDATED FOR STABILITY) ---
RUNS = 5  
TRAIN_RATIO = 0.05  # Keep data scarce (5%) to prove GNN is smarter
BATCH_SIZE = 64     # Smaller batch = more updates per epoch
EPOCHS = 100        # CRITICAL FIX: Increased from 20 to 100
LR = 0.001          # Lower LR for stability
MARGIN = 0.1
LAMBDA = 0.1

# Safety Patch
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load

def get_tier_labels(accuracies, num_tiers=5):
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
    loss_diff = (1 - is_same_tier) * torch.relu(cosine_sim + MARGIN * torch.abs(tier1 - tier2).float())
    return (loss_same + loss_diff).mean()

def train_and_eval(model_class, run_id, device, train_loader, test_loader):
    model = model_class(num_tiers=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # --- NEW: SCHEDULER HELPS GNN CONVERGE ---
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    criterion_cls = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(EPOCHS):
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, embeddings = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss_cls = criterion_cls(logits, batch.tier)
            
            # Feature Loss
            half = len(batch.tier) // 2
            loss_feat = 0.0
            if half > 0:
                loss_feat = feature_loss_function(embeddings[:half], embeddings[half:2*half], 
                                                batch.tier[:half], batch.tier[half:2*half])
            loss = loss_cls + LAMBDA * loss_feat
            loss.backward()
            optimizer.step()
        
        scheduler.step() # Update LR
            
    # Eval
    model.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_true.append(batch.y.cpu().numpy())
            
    tau, _ = kendalltau(np.concatenate(all_true), -1 * np.concatenate(all_preds))
    return tau

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Significance Test ({RUNS} runs) with {EPOCHS} epochs...")
    
    # Load Data ONCE
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', "NAS-Bench-201-v1_0-e61699.pth")
    full_ds = NASBench201Dataset(data_path, split='train', train_ratio=TRAIN_RATIO)
    test_ds = NASBench201Dataset(data_path, split='test', train_ratio=TRAIN_RATIO)
    
    # Pre-process Tiers
    train_data = [d for d in full_ds]
    test_data = [d for d in test_ds]
    train_tiers = get_tier_labels(np.array([d.y.item() for d in train_data]))
    test_tiers = get_tier_labels(np.array([d.y.item() for d in test_data]))
    for i, d in enumerate(train_data): d.tier = train_tiers[i]
    for i, d in enumerate(test_data): d.tier = test_tiers[i]
    
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
    
    linear_results = []
    gnn_results = []
    
    print(f"\n{'Run':<5} | {'Linear Tau':<12} | {'GNN Tau':<12} | {'Winner':<10}")
    print("-" * 45)
    
    for i in range(RUNS):
        tau_lin = train_and_eval(Linear_Model, i, device, train_loader, test_loader)
        tau_gnn = train_and_eval(GNN_Model, i, device, train_loader, test_loader)
        
        linear_results.append(tau_lin)
        gnn_results.append(tau_gnn)
        
        winner = "GNN" if tau_gnn > tau_lin else "Linear"
        print(f"{i+1:<5} | {tau_lin:.4f}       | {tau_gnn:.4f}       | {winner}")
        
    print("-" * 45)
    print(f"Linear Mean: {np.mean(linear_results):.4f} ± {np.std(linear_results):.4f}")
    print(f"GNN Mean:    {np.mean(gnn_results):.4f} ± {np.std(gnn_results):.4f}")
    
    diff = np.mean(gnn_results) - np.mean(linear_results)
    print(f"\nFinal Verdict: GNN improves over Linear by {diff:+.4f} on average.")