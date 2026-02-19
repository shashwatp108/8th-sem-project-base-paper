import torch
import numpy as np
import os

# --- SAFETY PATCH FOR PYTORCH 2.6+ ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load
# -------------------------------------

from torch_geometric.data import Data, Dataset
from nas_201_api import NASBench201API as API

OP_TO_INT = {
    'none': 0,
    'skip_connect': 1,
    'nor_conv_1x1': 2,
    'nor_conv_3x3': 3,
    'avg_pool_3x3': 4
}

def arch_str_to_graph(arch_str):
    nodes = arch_str.split('+')
    edge_list = []
    edge_features = []
    
    ops_n1 = nodes[0].strip('|').split('|')
    ops_n2 = nodes[1].strip('|').split('|')
    ops_n3 = nodes[2].strip('|').split('|')
    
    def add_edge(src, dst, op_name):
        real_name = op_name.split('~')[0]
        op_idx = OP_TO_INT[real_name]
        edge_list.append([src, dst])
        edge_features.append(op_idx)

    add_edge(0, 1, ops_n1[0])
    add_edge(0, 2, ops_n2[0])
    add_edge(1, 2, ops_n2[1])
    add_edge(0, 3, ops_n3[0])
    add_edge(1, 3, ops_n3[1])
    add_edge(2, 3, ops_n3[2])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    x = torch.eye(4) 
    op_attr = torch.tensor(edge_features, dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, edge_attr=op_attr)

class NASBench201Dataset(Dataset):
    def __init__(self, api_path, dataset_name='cifar10-valid', split='train', train_ratio=0.5):
        super().__init__()
        print(f"Loading NAS-Bench-201 from {api_path}...")
        self.api = API(api_path, verbose=False)
        self.dataset_name = dataset_name 
        
        self.num_archs = len(self.api)
        all_indices = np.arange(self.num_archs)
        np.random.seed(42) 
        np.random.shuffle(all_indices)
        
        split_idx = int(self.num_archs * train_ratio)
        
        if split == 'train':
            self.split_indices = all_indices[:split_idx]
        else:
            self.split_indices = all_indices[split_idx:]
            
        print(f"Dataset loaded. Split: {split}, Size: {len(self.split_indices)}")

    def len(self):
        return len(self.split_indices)

    def get(self, idx):
        # --- FIX 1: Explicitly cast NumPy int to Python int ---
        real_idx = int(self.split_indices[idx])
        
        arch_str = self.api.arch(real_idx)
        
        # --- FIX 2: Use try-except for robustness ---
        try:
            info = self.api.get_more_info(real_idx, self.dataset_name, is_random=False)
            accuracy = info['valid-accuracy']
        except Exception:
            # Fallback: Access dictionary directly if API helper fails
            meta_info = self.api.arch2infos_dict[real_idx][self.dataset_name]
            # Usually get the last epoch (199) or 'eval_acc1'
            if 'valid-accuracy' in meta_info:
                accuracy = meta_info['valid-accuracy']
            else:
                # If structure is raw, get last epoch 199's accuracy
                accuracy = meta_info.get_metrics(199)['eval_acc1']

        data = arch_str_to_graph(arch_str)
        data.y = torch.tensor([accuracy / 100.0], dtype=torch.float)
        
        return data

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "NAS-Bench-201-v1_0-e61699.pth" 
    
    data_path = os.path.join(current_dir, '..', 'data', file_name)
    data_path = os.path.abspath(data_path)

    print(f"Looking for file at: {data_path}")

    if os.path.exists(data_path):
        print("File found! Loading...")
        try:
            ds = NASBench201Dataset(data_path, split='test')
            sample = ds[0]
            print("\nSUCCESS! Phase 1 Complete.")
            print("-" * 30)
            print(f"Sample Data Object:\n{sample}")
            print(f" - Graph Nodes: {sample.x.shape}")
            print(f" - Graph Edges: {sample.edge_index.shape}")
            print(f" - Accuracy Label: {sample.y.item():.4f}")
            print("-" * 30)
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\nERROR: File NOT found.")