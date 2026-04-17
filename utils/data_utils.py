import os
import wfdb
import numpy as np
from sklearn.model_selection import StratifiedKFold


def load_gaitpdb_data(data_root):
    all_data = []
    all_labels = []
    
    for label, folder_name in enumerate(["Co", "Pd"]):
        folder_path = os.path.join(data_root, folder_name)
        if not os.path.exists(folder_path):
            print(f"⚠️  警告：文件夹 {folder_path} 不存在，跳过")
            continue
       
        for filename in os.listdir(folder_path):
            if filename.endswith(".txt"):
                file_path = os.path.join(folder_path, filename)
                try:
                    # 读取TXT文件：每行19个浮点数
                    raw_data = np.loadtxt(file_path, delimiter=None)
                    # 只取前16列（足底压力传感器数据）
                    pressure_data = raw_data[:, :16]
                    all_data.append(pressure_data)
                    all_labels.append(label)
                    print(f"✅ 成功读取：{filename}")
                except Exception as e:
                    print(f"❌ 读取文件失败：{filename}，错误：{e}")
    
    return all_data, np.array(all_labels)

def sliding_window(data, labels, window_size=100, stride=50):
    windows = []
    window_labels = []
    for i in range(len(data)):
        seq = data[i]
        label = labels[i]
        for j in range(0, len(seq) - window_size + 1, stride):
            window = seq[j:j+window_size, :]
            windows.append(window)
            window_labels.append(label)
    return np.array(windows), np.array(window_labels)

def normalize_data(X):
    X_min = X.min(axis=(0, 1), keepdims=True)
    X_max = X.max(axis=(0, 1), keepdims=True)
    return (X - X_min) / (X_max - X_min)

def select_redundant_channels(X):
    selected_channels = [0, 3, 6]
    return X[:, :, selected_channels]

def get_10fold_splits(X, y, random_state=42):
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
    return [(train_idx, test_idx) for train_idx, test_idx in skf.split(X, y)]