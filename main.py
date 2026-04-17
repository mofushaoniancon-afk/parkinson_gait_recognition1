import os
import numpy as np
from utils.data_utils import (
    load_gaitpdb_data, sliding_window, normalize_data,
    select_redundant_channels, get_10fold_splits
)
from utils.model_utils import count_parameters, calculate_sparsity, save_results_to_csv
from models.mq_tcn import build_mtcn, build_mqtcn
from experiments.train import run_10fold_training


def main():
    data_root = "./data/gaitpdb/1.0.0"
    checkpoint_dir = "./checkpoints"
    result_dir = "./results"
    os.makedirs(result_dir, exist_ok=True)

    window_size = 100
    stride = 50
    epochs = 50
    batch_size = 32

    print("=== 开始数据处理 ===")
    raw_data, labels = load_gaitpdb_data(data_root)
    print(f"加载完成：{len(raw_data)} 条记录，{len(labels)} 个标签")

    X, y = sliding_window(raw_data, labels, window_size=window_size, stride=stride)
    print(f"滑动窗口完成：{X.shape[0]} 个窗口，每个窗口 {X.shape[1]} 帧，{X.shape[2]} 个通道")

    X = normalize_data(X)
    print("归一化完成")

    X_reduced = select_redundant_channels(X)
    print(f"冗余剔除完成：原始通道数 {X.shape[2]}，筛选后通道数 {X_reduced.shape[2]}")

    folds = get_10fold_splits(X, y)
    folds_reduced = get_10fold_splits(X_reduced, y)
    print("十折交叉验证划分完成")

    print("\n=== 模型参数量与稀疏度统计 ===")
    mtcn = build_mtcn(in_channels=3)
    print(f"M-TCN(3通道) 参数量：{count_parameters(mtcn):.2f}万，稀疏度：{calculate_sparsity(mtcn) * 100:.2f}%")

    mqtcn = build_mqtcn(in_channels=3)
    print(f"MQ-TCN(3通道) 参数量：{count_parameters(mqtcn):.2f}万，稀疏度：{calculate_sparsity(mqtcn) * 100:.2f}%")

    print("\n=== 开始核心实验：MQ-TCN(3通道)十折交叉验证 ===")
    mqtcn_result = run_10fold_training(
        X=X_reduced, y=y, folds=folds_reduced,
        model_builder=build_mqtcn,
        model_name="mq_tcn_3ch",
        in_channels=3,
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_dir=checkpoint_dir
    )

    save_results_to_csv(mqtcn_result['fold_results'], os.path.join(result_dir, "mq_tcn_3ch_results.csv"))

    print("\n=== 可选实验：M-TCN(3通道)十折交叉验证 ===")
    mtcn_result = run_10fold_training(
        X=X_reduced, y=y, folds=folds_reduced,
        model_builder=build_mtcn,
        model_name="m_tcn_3ch",
        in_channels=3,
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_dir=checkpoint_dir
    )
    save_results_to_csv(mtcn_result['fold_results'], os.path.join(result_dir, "m_tcn_3ch_results.csv"))

    print("\n=== 所有实验完成 ===")


if __name__ == "__main__":
    main()