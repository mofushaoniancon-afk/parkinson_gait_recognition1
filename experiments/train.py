import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import accuracy_score, recall_score, precision_score
import os


def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    for x, y in tqdm(train_loader, desc="Training"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    se = recall_score(all_labels, all_preds, zero_division=0)
    sp = precision_score(all_labels, all_preds, zero_division=0)
    return total_loss / len(train_loader), acc, se, sp


def test_epoch(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Testing"):
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    se = recall_score(all_labels, all_preds, zero_division=0)
    sp = precision_score(all_labels, all_preds, zero_division=0)
    return total_loss / len(test_loader), acc, se, sp


def run_10fold_training(
        X, y, folds, model_builder,
        model_name="mq_tcn",
        in_channels=3,
        epochs=50,
        batch_size=32,
        lr_global=0.01,
        lr_full=0.001,
        lr_ttq=0.05,
        checkpoint_dir="checkpoints",
        device=None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    criterion = nn.CrossEntropyLoss()
    os.makedirs(checkpoint_dir, exist_ok=True)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(folds):
        print(f"\n=== 第 {fold + 1}/10 折 ===")
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        test_dataset = torch.utils.data.TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model = model_builder(in_channels=in_channels).to(device)

        ttq_params = []
        full_params = []
        other_params = []
        for name, param in model.named_parameters():
            if 'full_weight' in name:
                full_params.append(param)
            elif 'Wn' in name or 'Wp' in name:
                ttq_params.append(param)
            else:
                other_params.append(param)

        optimizer = optim.Adam([
            {'params': other_params, 'lr': lr_global},
            {'params': full_params, 'lr': lr_full},
            {'params': ttq_params, 'lr': lr_ttq}
        ])

        best_acc = 0
        best_se = 0
        best_sp = 0
        for epoch in range(epochs):
            train_loss, train_acc, train_se, train_sp = train_epoch(model, train_loader, optimizer, criterion, device)
            test_loss, test_acc, test_se, test_sp = test_epoch(model, test_loader, criterion, device)

            if test_acc > best_acc:
                best_acc = test_acc
                best_se = test_se
                best_sp = test_sp
                torch.save(model.state_dict(), os.path.join(checkpoint_dir, f"{model_name}_fold{fold + 1}.pth"))

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

        fold_results.append({
            'fold': fold + 1,
            'accuracy': best_acc,
            'sensitivity': best_se,
            'specificity': best_sp
        })
        print(f"第 {fold + 1} 折最佳结果：Acc={best_acc:.4f}, Se={best_se:.4f}, Sp={best_sp:.4f}")

    avg_acc = np.mean([r['accuracy'] for r in fold_results])
    avg_se = np.mean([r['sensitivity'] for r in fold_results])
    avg_sp = np.mean([r['specificity'] for r in fold_results])
    std_acc = np.std([r['accuracy'] for r in fold_results])
    std_se = np.std([r['sensitivity'] for r in fold_results])
    std_sp = np.std([r['specificity'] for r in fold_results])

    final_result = {
        'model': model_name,
        'avg_accuracy': avg_acc,
        'std_accuracy': std_acc,
        'avg_sensitivity': avg_se,
        'std_sensitivity': std_se,
        'avg_specificity': avg_sp,
        'std_specificity': std_sp,
        'fold_results': fold_results
    }

    print("\n=== 十折交叉验证最终结果 ===")
    print(f"Accuracy: {avg_acc:.4f} ± {std_acc:.4f}")
    print(f"Sensitivity: {avg_se:.4f} ± {std_se:.4f}")
    print(f"Specificity: {avg_sp:.4f} ± {std_sp:.4f}")

    return final_result

import numpy as np