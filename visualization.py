import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

LOG1_PATH = os.path.join(CHECKPOINT_DIR, "training_log.csv")
LOG2_PATH = os.path.join(CHECKPOINT_DIR, "training_log_v2.csv")

# =========================
# Test results (fill in after running evaluate.py)
# =========================
RESULTS = {
    "ResNet18-freeze": {
        "train_acc": 0.6354,
        "test_acc": 0.6354
    },
    "ResNet18-layer4": {
        "train_acc": 0.7448,
        "test_acc": 0.6859
    }
}

# =========================
# Plot style
# =========================
sns.set_theme(style="whitegrid", context="talk", palette="Set2")
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300


def load_logs():
    if not os.path.exists(LOG1_PATH):
        raise FileNotFoundError(f"File not found: {LOG1_PATH}")
    if not os.path.exists(LOG2_PATH):
        raise FileNotFoundError(f"File not found: {LOG2_PATH}")

    df1 = pd.read_csv(LOG1_PATH)
    df2 = pd.read_csv(LOG2_PATH)

    required_cols = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    for path, df in [(LOG1_PATH, df1), (LOG2_PATH, df2)]:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")

    df1["experiment"] = "ResNet18-freeze"
    df2["experiment"] = "ResNet18-layer4"

    return df1, df2


def prepare_long_format(df1, df2):
    all_df = pd.concat([df1, df2], ignore_index=True)

    acc_long = pd.concat([
        all_df[["epoch", "experiment", "train_acc"]]
        .rename(columns={"train_acc": "value"})
        .assign(metric="Train Accuracy"),

        all_df[["epoch", "experiment", "val_acc"]]
        .rename(columns={"val_acc": "value"})
        .assign(metric="Validation Accuracy")
    ], ignore_index=True)

    loss_long = pd.concat([
        all_df[["epoch", "experiment", "train_loss"]]
        .rename(columns={"train_loss": "value"})
        .assign(metric="Train Loss"),

        all_df[["epoch", "experiment", "val_loss"]]
        .rename(columns={"val_loss": "value"})
        .assign(metric="Validation Loss")
    ], ignore_index=True)

    return all_df, acc_long, loss_long


def plot_accuracy(acc_long):
    plt.figure(figsize=(12, 7))
    ax = sns.lineplot(
        data=acc_long,
        x="epoch",
        y="value",
        hue="experiment",
        style="metric",
        markers=True,
        dashes=True,
        linewidth=2.5
    )

    ax.set_title("Training and Validation Accuracy Curves", fontsize=18, pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Experiment / Metric", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "compare_accuracy.png"), bbox_inches="tight")
    plt.close()


def plot_loss(loss_long):
    plt.figure(figsize=(12, 7))
    ax = sns.lineplot(
        data=loss_long,
        x="epoch",
        y="value",
        hue="experiment",
        style="metric",
        markers=True,
        dashes=True,
        linewidth=2.5
    )

    ax.set_title("Training and Validation Loss Curves", fontsize=18, pad=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(title="Experiment / Metric", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "compare_loss.png"), bbox_inches="tight")
    plt.close()


def plot_final_bar(df1, df2):
    summary = pd.DataFrame([
        {
            "experiment": "ResNet18-freeze",
            "Best Validation Accuracy": df1["val_acc"].max(),
            "Test Accuracy": RESULTS["ResNet18-freeze"]["test_acc"]
        },
        {
            "experiment": "ResNet18-layer4",
            "Best Validation Accuracy": df2["val_acc"].max(),
            "Test Accuracy": RESULTS["ResNet18-layer4"]["test_acc"]
        }
    ])

    summary_long = summary.melt(
        id_vars="experiment",
        value_vars=["Best Validation Accuracy", "Test Accuracy"],
        var_name="Metric",
        value_name="Accuracy"
    )

    plt.figure(figsize=(10, 7))
    ax = sns.barplot(
        data=summary_long,
        x="experiment",
        y="Accuracy",
        hue="Metric"
    )

    ax.set_title("Final Performance Comparison", fontsize=18, pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=3, fontsize=11)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "compare_final_bar.png"), bbox_inches="tight")
    plt.close()


def print_summary(df1, df2):
    best_val_1 = df1["val_acc"].max()
    best_val_2 = df2["val_acc"].max()

    print("\nSummary")
    print("-" * 40)
    print(f"ResNet18-freeze  | Best Val Acc: {best_val_1:.4f} | Test Acc: {RESULTS['ResNet18-freeze']['test_acc']:.4f}")
    print(f"ResNet18-layer4  | Best Val Acc: {best_val_2:.4f} | Test Acc: {RESULTS['ResNet18-layer4']['test_acc']:.4f}")
    print("-" * 40)
    print(f"Validation improvement: {best_val_2 - best_val_1:+.4f}")
    print(f"Test improvement:       {RESULTS['ResNet18-layer4']['test_acc'] - RESULTS['ResNet18-freeze']['test_acc']:+.4f}")


def main():
    df1, df2 = load_logs()
    _, acc_long, loss_long = prepare_long_format(df1, df2)

    print_summary(df1, df2)

    plot_accuracy(acc_long)
    plot_loss(loss_long)
    plot_final_bar(df1, df2)

    print(f"\nFigures saved to: {FIG_DIR}")
    print("Generated files:")
    print("- compare_accuracy.png")
    print("- compare_loss.png")
    print("- compare_final_bar.png")


if __name__ == "__main__":
    main()
