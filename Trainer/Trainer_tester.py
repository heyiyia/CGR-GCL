import numpy as np
import logging
import os
from datetime import datetime
import torch
import torch.nn as nn
from collections import Counter
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_class_weights(train_dl, device, method="inverse"):
    all_labels = []
    for _, _, _, _, labels in train_dl:
        all_labels.extend(labels.cpu().numpy())

    class_counts = Counter(all_labels)
    num_classes = len(class_counts)
    total_samples = sum(class_counts.values())

    if method == "inverse":
        weights = torch.tensor([total_samples / (num_classes * class_counts[c]) for c in range(num_classes)])
    elif method == "log":
        weights = torch.tensor([1.0 / np.log(class_counts[c] / total_samples + 1e-6) for c in range(num_classes)])
    else:
        raise ValueError("Invalid method!")
    return weights.to(device)


def self_supervised_learning(model, train_loader, n_epoch, lr, device, min_ratio=0.3, max_ratio=0.8, dataset_name=None):
    optimizer = optim.Adam(model.parameters(), lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.9, patience=20)
    model.to(device)
    model.train()
    losses = []

    for epoch in range(n_epoch):
        epoch_losses = []
        for x, x1, x_aug1, x_aug2, _ in train_loader:
            x, x1, x_aug1, x_aug2 = x.to(device), x1.to(device), x_aug1.to(device), x_aug2.to(device)
            ratio = min_ratio + (max_ratio - min_ratio) * (epoch / (n_epoch - 1))
            loss = model(x, x1, x_aug1, x_aug2, ssl=True, ratio=ratio)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        mean_loss = np.mean(epoch_losses)
        losses.append(mean_loss)
        scheduler.step(mean_loss)
        print(f"Epoch: {epoch + 1}/{n_epoch}\t|\tLoss: {mean_loss:.4f}")

    if dataset_name:
        save_name = f'Pretrained_{dataset_name}.pkl'
        save_path = os.path.join('Pretrained_models', save_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model, save_path)


# 新增参数 seed，防止不同种子的模型相互覆盖
def finetuning(model, ft_loader, valid_loader, n_epoch, lr, device, dataset_name=None, training_mode=None, seed=42):
    model.to(device)
    class_weights = compute_class_weights(ft_loader, device)
    loss_func = nn.CrossEntropyLoss(weight=class_weights)

    for stage in range(2):
        best_acc = 0
        if stage == 0:
            print('Stage1: Freeze backbone, only train classifier!')
            min_lr = 1e-6
            for name, param in model.named_parameters():
                if 'classifier' not in name:
                    param.requires_grad = False
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        else:
            print('Stage2: Unfreeze all parameters and fine-tune the full model!')
            min_lr = 1e-8
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=lr / 2)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, mode='max', factor=0.8, min_lr=min_lr)

        for epoch in range(n_epoch):
            model.train()
            train_losses, train_preds, train_labels = [], [], []
            for x, _, _, _, y in ft_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = loss_func(pred, y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_losses.append(loss.item())
                train_preds.extend(pred.argmax(dim=1).cpu().numpy())
                train_labels.extend(y.cpu().numpy())

            train_acc = accuracy_score(train_labels, train_preds)
            train_loss = np.mean(train_losses)
            valid_loss, valid_acc, valid_auc = evaluate_epoch(model, valid_loader, loss_func, device)

            print(
                f"Epoch: {epoch + 1}/{n_epoch}\t|\tTrain Loss: {train_loss:.4f}\t|\tTrain Acc: {train_acc:.4f}\t|\tValid Loss: {valid_loss:.4f}\t|\tValid Acc: {valid_acc:.4f}")

            if valid_acc > best_acc:
                best_acc = valid_acc
                if dataset_name and training_mode:
                    save_name = f'Finetuned_{dataset_name}_{training_mode}_seed{seed}.pkl'
                    save_path = os.path.join('Finetuned_models', save_name)
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save(model, save_path)
            scheduler.step(valid_acc)


def evaluate_epoch(model, valid_loader, loss_func, device):
    model.eval()
    all_preds, all_labels, all_losses, all_logits = [], [], [], []
    with torch.no_grad():
        for x, _, _, _, y in valid_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_func(logits, y)
            all_losses.append(loss.item())

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_logits.extend(F.softmax(logits, dim=1).cpu().numpy())

    avg_loss = np.mean(all_losses)
    acc = accuracy_score(all_labels, all_preds)
    all_labels = np.array(all_labels)
    all_logits = np.array(all_logits)
    num_classes = all_logits.shape[1]

    if num_classes == 2:
        roc_score = roc_auc_score(all_labels, all_logits[:, 1])
    else:
        roc_score = roc_auc_score(all_labels, all_logits, multi_class='ovr', average='macro')

    return avg_loss, acc, roc_score


def test(model, test_loader, device, dataset_name=None):
    model.eval()
    all_preds, all_labels, pred_prob = [], [], []

    with torch.no_grad():
        for x, _, _, _, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            pred = F.softmax(pred, dim=1)

            pred_prob.extend(pred.cpu().numpy())
            all_preds.extend(pred.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_labels = np.array(all_labels)
    pred_prob = np.array(pred_prob)
    num_classes = pred_prob.shape[1]
    if num_classes == 2:
        roc_score = roc_auc_score(all_labels, pred_prob[:, 1])
    else:
        roc_score = roc_auc_score(all_labels, pred_prob, multi_class='ovr', average='macro')

    sensitivity = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    print("===== Final Test Metrics =====")
    print(f"AUC: {roc_score:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Confusion Matrix:\n{conf_matrix}")

    return roc_score, accuracy, f1, sensitivity, precision