# dataset.py

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class IKDataset(Dataset):
    """自定义逆运动学数据集"""
    def __init__(self, X, Y):
        # 将 numpy 数组转换为 torch tensors
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()

    def __len__(self):
        # 返回数据集的总样本数
        return len(self.Y)

    def __getitem__(self, idx):
        # 根据索引返回一个样本
        return self.X[idx], self.Y[idx]

# 运行时缓存标准化统计，供 main 或推理时使用
STANDARDIZE_STATS = {
    "x_mean": None,
    "x_std": None,
    "y_mean": None,
    "y_std": None,
}

def _standardize(train_arr, val_arr):
    mean = train_arr.mean(axis=0, keepdims=True)
    std = train_arr.std(axis=0, keepdims=True) + 1e-8
    return (train_arr - mean) / std, (val_arr - mean) / std, mean, std


def get_data_loaders(dataset_path, batch_size, val_split=0.01, random_state=42):
    """
    加载数据并创建训练和验证的 DataLoader。
    (此版本不使用 scikit-learn)
    额外：对 X/Y 进行标准化，统计量保存在 STANDARDIZE_STATS 中。
    """
    # 1. 加载数据
    print(f"从 '{dataset_path}' 加载数据...")
    data = np.load(dataset_path)
    X_raw = data['X']
    Y_raw = data['Y']
    # 可选的关节上下限（用于推理时约束）
    joint_lower = data.get('joint_lower')
    joint_upper = data.get('joint_upper')
    print("数据加载完成。")
    print(f"  输入 X 的维度: {X_raw.shape}")
    print(f"  标签 Y 的维度: {Y_raw.shape}")

    # --- 打乱并划分 ---
    num_samples = X_raw.shape[0]
    indices = np.arange(num_samples)
    if random_state is not None:
        np.random.seed(random_state)
    np.random.shuffle(indices)
    split_point = int(np.floor(num_samples * (1 - val_split)))
    train_indices = indices[:split_point]
    val_indices = indices[split_point:]
    X_train, Y_train = X_raw[train_indices], Y_raw[train_indices]
    X_val, Y_val = X_raw[val_indices], Y_raw[val_indices]

    # --- 标准化：分别对 X 和 Y ---
    X_train_std, X_val_std, x_mean, x_std = _standardize(X_train, X_val)
    Y_train_std, Y_val_std, y_mean, y_std = _standardize(Y_train, Y_val)

    STANDARDIZE_STATS.update({
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "y_mean": y_mean.astype(np.float32),
        "y_std": y_std.astype(np.float32),
        "joint_lower": joint_lower.astype(np.float32) if joint_lower is not None else None,
        "joint_upper": joint_upper.astype(np.float32) if joint_upper is not None else None,
    })

    # 3. 创建 PyTorch Dataset 实例
    train_dataset = IKDataset(X_train_std, Y_train_std)
    val_dataset = IKDataset(X_val_std, Y_val_std)

    # 显式使用 CPU generator，避免默认 CUDA 设备导致 randperm 设备不匹配
    cpu_gen = torch.Generator(device='cpu')

    # 4. 创建 PyTorch DataLoader 实例
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 训练时打乱数据
        generator=cpu_gen,
    )
    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False, # 验证时不需要打乱
        generator=cpu_gen,
    )

    return train_loader, val_loader, X_raw.shape[1], Y_raw.shape[1]