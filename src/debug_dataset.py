import torch
import numpy as np
import os
import sys

# --- SAFETY PATCH ---
_original_torch_load = torch.load
def safe_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = safe_torch_load
# --------------------

from nas_201_api import NASBench201API as API

def diagnosis():
    # 1. Locate the file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "NAS-Bench-201-v1_0-e61699.pth" # Using your specific version
    data_path = os.path.join(current_dir, '..', 'data', file_name)
    data_path = os.path.abspath(data_path)
    
    print(f"--- DIAGNOSIS START ---")
    print(f"Target File: {data_path}")
    
    if not os.path.exists(data_path):
        print("CRITICAL: File not found.")
        return

    # 2. Load API Manually
    print("Loading API...")
    try:
        api = API(data_path, verbose=False)
        print("API Loaded successfully.")
    except Exception as e:
        print(f"CRITICAL: API Load Failed: {e}")
        return

    # 3. Check Internal State
    print("\n[State Check]")
    print(f"API Length (len(api)): {len(api)}")
    
    # Check meta_archs
    if hasattr(api, 'meta_archs'):
        print(f"Meta Archs Count: {len(api.meta_archs)}")
    else:
        print("CRITICAL: api.meta_archs is missing!")

    # Check arch2infos_dict
    if hasattr(api, 'arch2infos_dict'):
        print(f"Arch2Infos Keys: {len(api.arch2infos_dict)}")
        # Check first and last keys
        keys = list(api.arch2infos_dict.keys())
        print(f"Min Key: {min(keys)}, Max Key: {max(keys)}")
        
        # Check for -1 in keys
        if -1 in api.arch2infos_dict:
            print("WARNING: Found -1 in dictionary keys.")
        else:
            print("Confirmed: -1 is NOT in dictionary keys.")
    else:
        print("CRITICAL: api.arch2infos_dict is missing!")

    # 4. Simulate Dataset Creation
    print("\n[Simulation]")
    num_archs = len(api)
    all_indices = np.arange(num_archs)
    
    # Print array stats BEFORE shuffle
    print(f"Indices before shuffle: Min={all_indices.min()}, Max={all_indices.max()}")
    
    np.random.seed(42)
    np.random.shuffle(all_indices)
    
    # Print array stats AFTER shuffle
    print(f"Indices after shuffle: Min={all_indices.min()}, Max={all_indices.max()}")

    # Simulate Split
    split_idx = int(num_archs * 0.5)
    test_indices = all_indices[split_idx:]
    
    print(f"Test Split Size: {len(test_indices)}")
    print(f"First 5 indices in Test Split: {test_indices[:5]}")
    
    # 5. Simulate Retrieval (The Crash Point)
    first_idx = test_indices[0]
    print(f"\nAttempting to retrieve Index: {first_idx}")
    
    try:
        arch_str = api.arch(first_idx)
        print(f"Architecture String: {arch_str}")
        
        # This is where it crashed for you
        print("Attempting get_more_info...")
        info = api.get_more_info(first_idx, 'cifar10-valid', is_random=False)
        print(f"SUCCESS! Accuracy: {info['valid-accuracy']}")
        
    except ValueError as ve:
        print(f"CAUGHT EXPECTED ERROR: {ve}")
        print("Analysis: The index passed was rejected.")
    except Exception as e:
        print(f"Unexpected Error: {e}")

if __name__ == "__main__":
    diagnosis()