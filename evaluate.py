import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

# --- 1. Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "test")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints", "best_model_v2.pth")
NUM_CLASSES = 200
BATCH_SIZE = 32

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def evaluate_model():
    # --- 2. Load model (ResNet18) ---
    test_dataset = datasets.ImageFolder(DATA_PATH, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Model loaded. Best val acc: {checkpoint.get('best_val_acc', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    all_preds, all_probs, all_labels = [], [], []
    correct_samples, incorrect_samples = [], []

    print("Running evaluation on test set...")
    with torch.no_grad():
        for images, labels in test_loader:
            images_dev, labels_dev = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images_dev)

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            for i in range(len(preds)):
                if preds[i] == labels_dev[i] and len(correct_samples) < 2:
                    correct_samples.append((images[i], preds[i].item(), labels[i].item()))
                elif preds[i] != labels_dev[i] and len(incorrect_samples) < 2:
                    incorrect_samples.append((images[i], preds[i].item(), labels[i].item()))

    all_probs, all_preds, all_labels = np.array(all_probs), np.array(all_preds), np.array(all_labels)

    # --- 3. Compute metrics ---
    acc = accuracy_score(all_labels, all_preds)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro',
                                                                    zero_division=0)
    p_weight, r_weight, f1_weight, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted',
                                                                       zero_division=0)
    auc_roc = roc_auc_score(all_labels, all_probs, multi_class='ovr')

    with open(os.path.join(BASE_DIR, "evaluation_results.txt"), "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nPrecision (Macro/Weighted): {p_macro:.4f} / {p_weight:.4f}\n")
        f.write(
            f"Recall (Macro/Weighted): {r_macro:.4f} / {r_weight:.4f}\nF1-score (Macro/Weighted): {f1_macro:.4f} / {f1_weight:.4f}\n")
        f.write(f"AUC-ROC: {auc_roc:.4f}\n")

    # --- 4. Confusion matrix ---
    plt.figure(figsize=(20, 15))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, cmap='Blues', xticklabels=False, yticklabels=False)
    plt.title("Confusion Matrix (200 Classes)")
    plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"))
    plt.close()

    # --- 5. Prediction visualization ---
    class_names = test_dataset.classes

    samples_to_show = correct_samples + incorrect_samples
    plt.figure(figsize=(12, 10))

    print("\n--- Sample Predictions ---")
    for i, (img, pred_idx, true_idx) in enumerate(samples_to_show):
        true_name = class_names[true_idx]
        pred_name = class_names[pred_idx]

        plt.subplot(2, 2, i + 1)
        img = np.clip(img.permute(1, 2, 0).numpy() * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406], 0, 1)
        plt.imshow(img)

        is_correct = (pred_idx == true_idx)
        color = "green" if is_correct else "red"

        plt.title(f"True: {true_name}\nPred: {pred_name}", color=color, fontsize=9)
        plt.axis('off')

        status = "Correct" if is_correct else "Wrong"
        print(f"Case {i + 1} [{status}]: True='{true_name}', Pred='{pred_name}'")

    plt.tight_layout()
    plt.suptitle("Case Study: Bird Species Classification", fontsize=16)
    plt.subplots_adjust(top=0.88)
    plt.savefig(os.path.join(BASE_DIR, "predictions_visual.png"))


if __name__ == "__main__":
    evaluate_model()
