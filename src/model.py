import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

class GNNEncoder(nn.Module):
    """
    Feature Extractor Module (Corresponds to Fig. 2 Left Side).
    """
    def __init__(self, input_dim=4, hidden_dim=128, edge_dim=5, num_layers=3):
        super(GNNEncoder, self).__init__()
        
        # --- FIX: Project Input Nodes to Match Hidden Dimension ---
        # GINEConv requires Node Dim == Edge Dim because it adds them together.
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # 1. Layers
        # Now all layers operate on 'hidden_dim' because we projected the input first.
        for _ in range(num_layers):
            nn_layer = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), 
                nn.ReLU(), 
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINEConv(nn_layer, train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        # Embedding for Edge Features (Operations 0-4)
        self.edge_embedding = nn.Embedding(edge_dim, hidden_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        """
        x: [Num_Nodes, 4] -> Projected to [Num_Nodes, 128]
        edge_attr: [Num_Edges] -> Embedded to [Num_Edges, 128]
        """
        
        # 1. Project Node Features up to 128
        x = self.input_proj(x) 
        
        # 2. Embed Edge Features up to 128
        edge_embeddings = self.edge_embedding(edge_attr)
        
        # 3. Graph Convolution Loop
        for conv, bn in zip(self.convs, self.bns):
            # Now x and edge_embeddings are both 128, so they can be added.
            x = conv(x, edge_index, edge_embeddings) 
            x = bn(x)
            x = F.relu(x)
        
        # 4. Global Pooling
        embedding = global_mean_pool(x, batch)
        
        return embedding

class CoarseSurrogate(nn.Module):
    """
    The Full Model: GNN Encoder + Tier Classifier.
    """
    def __init__(self, num_tiers=5, hidden_dim=128):
        super(CoarseSurrogate, self).__init__()
        
        # 1. Feature Extractor
        self.encoder = GNNEncoder(input_dim=4, hidden_dim=hidden_dim)
        
        # 2. Classifier (MLP)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_tiers) 
        )
        
    def forward(self, x, edge_index, edge_attr, batch):
        embedding = self.encoder(x, edge_index, edge_attr, batch)
        logits = self.classifier(embedding)
        return logits, embedding 

# --- QUICK TEST BLOCK ---
if __name__ == "__main__":
    from dataset import NASBench201Dataset
    import os
    
    # --- SAFETY PATCH FOR PYTORCH 2.6+ ---
    _original_torch_load = torch.load
    def safe_torch_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)
    torch.load = safe_torch_load
    # -------------------------------------
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "NAS-Bench-201-v1_0-e61699.pth" 
    data_path = os.path.join(current_dir, '..', 'data', file_name)
    data_path = os.path.abspath(data_path)
    
    if os.path.exists(data_path):
        print("Loading dataset for model test...")
        # Note: We must initialize dataset inside main to pick up the monkey patch if importing from same file
        ds = NASBench201Dataset(data_path, split='test')
        sample = ds[0]
        
        model = CoarseSurrogate(num_tiers=5)
        print("\nModel Created.")
        
        batch = torch.zeros(sample.x.shape[0], dtype=torch.long)
        
        # Forward Pass
        logits, emb = model(sample.x, sample.edge_index, sample.edge_attr, batch)
        
        print("\n--- TEST SUCCESSFUL ---")
        print(f"Input Nodes: {sample.x.shape}")
        print(f"Output Logits: {logits.shape} (Should be [1, 5])")
        print(f"Embedding: {emb.shape} (Should be [1, 128])")
    else:
        print("Data file not found.")