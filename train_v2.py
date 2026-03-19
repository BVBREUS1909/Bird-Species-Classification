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


def calculate_accuracy(outputs, labels):
    preds = torch.argmax(outputs, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


class EarlyStopping:
    """
    Monitor metric (higher is better, e.g. val_acc).
    """
    def __init__(self, patience=6, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0

    def step(self, score):
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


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


def create_optimizer(model, config):
    if config["model_name"] == "baseline":
        return optim.AdamW(
            model.parameters(),
            lr=config["fc_lr"],
            weight_decay=config["weight_decay"]
        )

    if config["model_name"] == "resnet18":
        mode = config["fine_tune_mode"]

        if mode == "freeze":
            return optim.AdamW(
                model.fc.parameters(),
                lr=config["fc_lr"],
                weight_decay=config["weight_decay"]
            )

        elif mode == "layer4":
            return optim.AdamW(
                [
                    {"params": model.layer4.parameters(), "lr": config["backbone_lr"]},
                    {"params": model.fc.parameters(), "lr": config["fc_lr"]}
                ],
                weight_decay=config["weight_decay"]
            )

        elif mode == "all":
            backbone_params = []
            fc_params = []

            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                if name.startswith("fc."):
                    fc_params.append(param)
                else:
                    backbone_params.append(param)

            return optim.AdamW(
                [
                    {"params": backbone_params, "lr": config["backbone_lr"]},
                    {"params": fc_params, "lr": config["fc_lr"]}
                ],
                weight_decay=config["weight_decay"]
            )

    raise ValueError("Unsupported model or fine_tune_mode")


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


def get_lr_info(optimizer):
    lrs = [group["lr"] for group in optimizer.param_groups]
    if len(lrs) == 1:
        return lrs[0], lrs[0]
    return min(lrs), max(lrs)


def run_one_epoch(model, dataloader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    is_train = optimizer is not None

    if is_train:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        if is_train:
            if scaler is not None and use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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


def main():
    config = {
        "seed": 42,

        "model_name": "resnet18",
        "pretrained": True,
        "fine_tune_mode": "layer4",

        "batch_size": 32,
        "num_workers": 2,
        "epochs": 20,

        "backbone_lr": 1e-4,
        "fc_lr": 5e-4,
        "weight_decay": 1e-4,

        "scheduler_name": "cosine",
        "step_size": 5,
        "gamma": 0.1,

        "label_smoothing": 0.1,
        "early_stop_patience": 6,
        "early_stop_min_delta": 0.001
    }

    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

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

    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    early_stopper = EarlyStopping(
        patience=config["early_stop_patience"],
        min_delta=config["early_stop_min_delta"]
    )

    best_val_acc = 0.0
    best_epoch = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    history = []

    print("Training started...")
    start_time = time.time()

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_acc = run_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp
        )

        val_loss, val_acc = run_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            scaler=None,
            use_amp=use_amp
        )

        if scheduler is not None:
            scheduler.step()

        backbone_lr, fc_lr = get_lr_info(optimizer)

        epoch_log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "backbone_lr": backbone_lr,
            "fc_lr": fc_lr
        }
        history.append(epoch_log)

        print(
            f"Epoch [{epoch}/{config['epochs']}] | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f} | "
            f"backbone_lr={backbone_lr:.6f}, fc_lr={fc_lr:.6f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_model_wts = copy.deepcopy(model.state_dict())

            save_path = os.path.join(CHECKPOINT_DIR, "best_model_v2.pth")
            torch.save({
                "model_name": config["model_name"],
                "fine_tune_mode": config["fine_tune_mode"],
                "num_classes": num_classes,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "state_dict": best_model_wts,
                "class_to_idx": train_loader.dataset.class_to_idx,
                "config": config
            }, save_path)

            print(f"Best model saved to: {save_path}")

        if early_stopper.step(val_acc):
            print("Early Stopping triggered.")
            break

    total_time = time.time() - start_time
    print(f"Training complete, total time: {total_time / 60:.2f} min")

    history_csv_path = os.path.join(CHECKPOINT_DIR, "training_log_v2.csv")
    save_history_to_csv(history, history_csv_path)
    print(f"Training log saved to: {history_csv_path}")

    model.load_state_dict(best_model_wts)

    test_loss, test_acc = run_one_epoch(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        scaler=None,
        use_amp=use_amp
    )

    print(f"Best validation epoch: {best_epoch}, best_val_acc={best_val_acc:.4f}")
    print(f"Test results | test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")


if __name__ == "__main__":
    main()
