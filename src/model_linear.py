import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearSurrogate(nn.Module):
    """
    A simple baseline model that ignores graph structure.
    It treats the neural architecture as a flat list of 6 operations.
    """
    def __init__(self, num_tiers=5, hidden_dim=128, num_ops=5, num_edges=6):
        super(LinearSurrogate, self).__init__()
        
        # 1. Embedding Layer for Operations
        # Input: Index of operation (0-4) -> Output: Vector of size hidden_dim
        self.edge_embedding = nn.Embedding(num_ops, hidden_dim)
        
        # 2. Flattening
        # We have 6 edges. We will concatenate their embeddings.
        # Input to MLP = 6 * hidden_dim
        self.flat_dim = num_edges * hidden_dim
        
        # 3. MLP (The "Linear" part)
        self.classifier = nn.Sequential(
            nn.Linear(self.flat_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_tiers)
        )
        
    def forward(self, x, edge_index, edge_attr, batch):
        """
        Args:
            x, edge_index: IGNORED (These contain graph structure)
            edge_attr: Contains the operation types (0-4) for the 6 edges.
            batch: Used to determine batch size.
        """
        # Step 1: Reshape edge attributes to [Batch_Size, 6]
        # NAS-Bench-201 always has exactly 6 edges per architecture.
        # edge_attr comes in as a flat list [Batch_Size * 6]
        batch_size = batch.max().item() + 1
        ops = edge_attr.view(batch_size, -1) # Shape: [Batch, 6]
        
        # Step 2: Embed the operations
        # Shape: [Batch, 6, hidden_dim]
        emb = self.edge_embedding(ops)
        
        # Step 3: Flatten
        # Shape: [Batch, 6 * hidden_dim]
        emb_flat = emb.view(batch_size, -1)
        
        # Step 4: Classify
        logits = self.classifier(emb_flat)
        
        # We return emb_flat as the "embedding" for the loss function
        return logits, emb_flat