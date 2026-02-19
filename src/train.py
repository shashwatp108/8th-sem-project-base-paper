import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from tqdm import tqdm
from scipy.stats import kendalltau

# --- SAFETY PATCH ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load
# --------------------

from torch_geometric.loader import DataLoader
from dataset import NASBench201Dataset
from model import CoarseSurrogate
# from linear_module import LinearSurrogate as CoarseSurrogate

# --- CONFIGURATION ---
BATCH_SIZE = 128
EPOCHS = 20  
LR = 0.001
NUM_TIERS = 5
LAMBDA = 0.1 
MARGIN = 0.1 

def get_tier_labels(accuracies, num_tiers=5):
    """
    Assigns a Tier ID (0 to K-1) to each architecture based on accuracy.
    """
    thresholds = np.linspace(0, 100, num_tiers + 1)[::-1] 
    tiers = np.zeros_like(accuracies, dtype=int)
    
    acc_percentiles = np.percentile(accuracies, thresholds)
    
    for i in range(num_tiers):
        mask = (accuracies <= acc_percentiles[i]) & (accuracies > acc_percentiles[i+1])
        tiers[mask] = i
        
    return torch.tensor(tiers, dtype=torch.long)

def feature_loss_function(emb1, emb2, tier1, tier2):
    """
    Implements Equation (2) from the paper: Feature Loss.
    """
    cosine_sim = nn.functional.cosine_similarity(emb1, emb2)
    is_same_tier = (tier1 == tier2).float()
    
    loss_same = is_same_tier * (1 - cosine_sim)
    
    tier_diff = torch.abs(tier1 - tier2).float()
    margin_target = MARGIN * tier_diff
    
    loss_diff = (1 - is_same_tier) * torch.relu(cosine_sim + margin_target)
    
    return (loss_same + loss_diff).mean()

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using Device: {device}")

    # 1. Load Data
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "NAS-Bench-201-v1_0-e61699.pth"
    data_path = os.path.join(current_dir, '..', 'data', file_name)
    data_path = os.path.abspath(data_path)

    print("Loading Dataset (Train/Test Split)...")
    # full_ds = NASBench201Dataset(data_path, split='train', train_ratio=0.8) 
    # NEW: Use only 5% of data (~780 samples) to test true generalization
    full_ds = NASBench201Dataset(data_path, split='train', train_ratio=0.05)
    test_ds = NASBench201Dataset(data_path, split='test', train_ratio=0.8)   
    
    # --- FIX: Convert Dataset to Memory List to Persist Attributes ---
    print("Materializing Datasets into Memory...")
    train_data_list = [data for data in tqdm(full_ds, desc="Loading Train Data")]
    test_data_list = [data for data in tqdm(test_ds, desc="Loading Test Data")]

    # 2. Assign Tiers to the LIST items (Persisting them)
    print("Assigning Tiers...")
    
    # Train Tiers
    train_accs = [data.y.item() for data in train_data_list]
    train_tiers = get_tier_labels(np.array(train_accs), NUM_TIERS)
    for i, data in enumerate(train_data_list):
        data.tier = train_tiers[i]

    # Test Tiers
    test_accs = [data.y.item() for data in test_data_list]
    test_tiers = get_tier_labels(np.array(test_accs), NUM_TIERS)
    for i, data in enumerate(test_data_list):
        data.tier = test_tiers[i]

    # 3. Data Loaders (Now using the persistent lists)
    train_loader = DataLoader(train_data_list, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data_list, batch_size=BATCH_SIZE, shuffle=False)

    # 4. Model Setup
    model = CoarseSurrogate(num_tiers=NUM_TIERS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion_cls = nn.CrossEntropyLoss()

    # 5. Training Loop
    print("\nStarting Training...")
    model.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Forward Pass
            logits, embeddings = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            # Classification Loss (L2)
            loss_cls = criterion_cls(logits, batch.tier)
            
            # Feature Loss (L1)
            half_size = len(batch.tier) // 2
            if half_size > 0:
                emb1, emb2 = embeddings[:half_size], embeddings[half_size:2*half_size]
                tier1, tier2 = batch.tier[:half_size], batch.tier[half_size:2*half_size]
                loss_feat = feature_loss_function(emb1, emb2, tier1, tier2)
            else:
                loss_feat = 0.0

            # Total Loss
            loss = loss_cls + LAMBDA * loss_feat
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")

    # 6. Evaluation
    print("\nEvaluating on Test Set...")
    model.eval()
    
    all_preds = []
    all_labels = []
    all_embeddings = []
    all_true_accs = []
    
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits, emb = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            
            preds = torch.argmax(logits, dim=1)
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch.tier.cpu().numpy())
            all_embeddings.append(emb.cpu().numpy())
            all_true_accs.append(batch.y.cpu().numpy())
            
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    all_embeddings = np.concatenate(all_embeddings)
    all_true_accs = np.concatenate(all_true_accs)
    
    # Calculate Kendall's Tau
    tau, _ = kendalltau(all_true_accs, -1 * all_preds)
    print(f"\n--- RESULTS ---")
    print(f"Kendall's Tau (Rank Correlation): {tau:.4f}")
    
    save_path = os.path.join(current_dir, '..', 'results.npz')
    np.savez(save_path, 
             preds=all_preds, 
             labels=all_labels, 
             embeddings=all_embeddings, 
             accuracies=all_true_accs)
    
    print(f"Results saved to {save_path}")

if __name__ == "__main__":
    train()