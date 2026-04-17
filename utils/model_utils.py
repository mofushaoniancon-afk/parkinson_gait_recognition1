import torch
import numpy as np

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    return total_params / 10000

def calculate_sparsity(model, t=0.05):
    total_params = 0
    zero_params = 0
    for name, param in model.named_parameters():
        if 'full_weight' in name:
            abs_weight = torch.abs(param.data)
            delta = torch.quantile(abs_weight, 1 - t)
            zero = torch.sum(abs_weight < delta).item()
            zero_params += zero
            total_params += param.numel()
        else:
            total_params += param.numel()
    return zero_params / total_params if total_params > 0 else 0.0

def save_results_to_csv(results, filename):
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"结果已保存至：{filename}")