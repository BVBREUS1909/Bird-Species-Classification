import os
import csv
import copy
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import BaselineCNN, build_resnet18, set_resnet_trainable_layers
from dataloader import check_dataset_exists, split_dataset, get_dataloader, ORIGINAL_DATA_DIR


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def calculate_accuracy(outputs, labels):
    preds = torch.argmax(outputs, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def run_one_epoch(model, dataloader, criterion, device, optimizer=None):
    is_train = optimizer is not None

    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        acc = calculate_accuracy(outputs, labels)

        running_loss += loss.item() * batch_size
        running_acc += acc * batch_size
        total_samples += batch_size

    epoch_loss = running_loss / total_samples
    epoch_acc = running_acc / total_samples

    return epoch_loss, epoch_acc


def save_history_to_csv(history, save_path):
    if not history:
        return

    fieldnames = list(history[0].keys())

    with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def create_model(config, num_classes):
    model_name = config["model_name"]

    if model_name == "baseline":
        model = BaselineCNN(num_classes=num_classes)

    elif model_name == "resnet18":
        model = build_resnet18(
            num_classes=num_classes,
            pretrained=config["pretrained"]
        )
        model = set_resnet_trainable_layers(
            model,
            mode=config["fine_tune_mode"]
        )
    else:
        raise ValueError("model_name must be 'baseline' or 'resnet18'")

    return model


def create_scheduler(optimizer, config):
    scheduler_name = config["scheduler_name"]

    if scheduler_name == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config["step_size"],
            gamma=config["gamma"]
        )
    elif scheduler_name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["epochs"]
        )
    elif scheduler_name == "none":
        scheduler = None
    else:
        raise ValueError("scheduler_name must be 'step', 'cosine', or 'none'")

    return scheduler


def main():
    config = {
        "seed": 42,
        "model_name": "resnet18",
        "pretrained": True,
        "fine_tune_mode": "freeze",
        "batch_size": 32,
        "num_workers": 2,
        "epochs": 15,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "scheduler_name": "step",
        "step_size": 5,
        "gamma": 0.1,
        "early_stop_patience": 5,
        "early_stop_min_delta": 0.0
    }

    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Checking dataset...")
    check_dataset_exists()
    split_dataset(ORIGINAL_DATA_DIR)

    print("Building DataLoader...")
    train_loader = get_dataloader("train", batch_size=config["batch_size"], num_workers=config["num_workers"])
    val_loader = get_dataloader("val", batch_size=config["batch_size"], num_workers=config["num_workers"])
    test_loader = get_dataloader("test", batch_size=config["batch_size"], num_workers=config["num_workers"])

    num_classes = len(train_loader.dataset.classes)
    print(f"Number of classes: {num_classes}")

    model = create_model(config, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )
    scheduler = create_scheduler(optimizer, config)
    early_stopper = EarlyStopping(
        patience=config["early_stop_patience"],
        min_delta=config["early_stop_min_delta"]
    )

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    history = []

    print("Training started...")
    start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, device, optimizer=None
        )

        if scheduler is not None:
            scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": current_lr
        }
        history.append(epoch_log)

        print(
            f"Epoch [{epoch}/{config['epochs']}] | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())

            save_path = os.path.join(CHECKPOINT_DIR, "best_model.pth")
            torch.save({
                "model_name": config["model_name"],
                "fine_tune_mode": config["fine_tune_mode"],
                "num_classes": num_classes,
                "state_dict": best_model_wts,
                "class_to_idx": train_loader.dataset.class_to_idx,
                "config": config
            }, save_path)

            print(f"Best model saved to: {save_path}")

        if early_stopper.step(val_loss):
            print("Early Stopping triggered.")
            break

    total_time = time.time() - start_time
    print(f"Training complete, total time: {total_time / 60:.2f} min")

    history_csv_path = os.path.join(CHECKPOINT_DIR, "training_log.csv")
    save_history_to_csv(history, history_csv_path)
    print(f"Training log saved to: {history_csv_path}")

    model.load_state_dict(best_model_wts)

    test_loss, test_acc = run_one_epoch(
        model, test_loader, criterion, device, optimizer=None
    )

    print(f"Test results | test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
