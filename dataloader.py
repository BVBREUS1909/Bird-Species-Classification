import os
import shutil

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# =========================
# Path configuration (relative to this file)
# =========================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

ORIGINAL_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "CUB_200_2011", "images")

TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "train")
VAL_DIR = os.path.join(PROJECT_ROOT, "data", "val")
TEST_DIR = os.path.join(PROJECT_ROOT, "data", "test")


def check_dataset_exists():
    if os.path.exists(ORIGINAL_DATA_DIR):
        print("Original dataset found, skipping download.")
        print(f"Image directory: {ORIGINAL_DATA_DIR}")
    else:
        raise FileNotFoundError(
            f"Dataset image directory not found: {ORIGINAL_DATA_DIR}\n"
            "Please download CUB_200_2011 and place it under data/CUB_200_2011/."
        )


def split_dataset(source_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    if os.listdir(TRAIN_DIR) or os.listdir(VAL_DIR) or os.listdir(TEST_DIR):
        print("Existing train/val/test folders detected, skipping split.")
        print(f"Train dir: {TRAIN_DIR}")
        print(f"Val dir:   {VAL_DIR}")
        print(f"Test dir:  {TEST_DIR}")
        return

    print("Splitting dataset 70/15/15, copying images...")

    classes = os.listdir(source_dir)

    for cls in classes:
        cls_dir = os.path.join(source_dir, cls)

        if not os.path.isdir(cls_dir):
            continue

        images = os.listdir(cls_dir)
        if len(images) < 2:
            print(f"Class {cls} has too few images, skipped.")
            continue

        train_val_imgs, test_imgs = train_test_split(
            images,
            test_size=test_ratio,
            random_state=random_seed
        )

        val_relative_ratio = val_ratio / (train_ratio + val_ratio)
        train_imgs, val_imgs = train_test_split(
            train_val_imgs,
            test_size=val_relative_ratio,
            random_state=random_seed
        )

        for split_imgs, target_dir in zip(
            [train_imgs, val_imgs, test_imgs],
            [TRAIN_DIR, VAL_DIR, TEST_DIR]
        ):
            target_cls_dir = os.path.join(target_dir, cls)
            os.makedirs(target_cls_dir, exist_ok=True)

            for img in split_imgs:
                src_path = os.path.join(cls_dir, img)
                dst_path = os.path.join(target_cls_dir, img)
                shutil.copy2(src_path, dst_path)

    print("Dataset split complete!")
    print(f"Train dir: {TRAIN_DIR}")
    print(f"Val dir:   {VAL_DIR}")
    print(f"Test dir:  {TEST_DIR}")


def get_dataloader(split, batch_size, num_workers=2):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if split == "train":
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2
            ),
            transforms.ToTensor(),
            normalize
        ])
        data_dir = TRAIN_DIR
        shuffle = True

    elif split == "val":
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])
        data_dir = VAL_DIR
        shuffle = False

    elif split == "test":
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize
        ])
        data_dir = TEST_DIR
        shuffle = False

    else:
        raise ValueError("split must be 'train', 'val', or 'test'")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=(split == "train")
    )


def main():
    try:
        check_dataset_exists()
        split_dataset(ORIGINAL_DATA_DIR)

        print("\nTesting DataLoader interface...")
        train_loader = get_dataloader("train", batch_size=16)
        images_tensor, labels_tensor = next(iter(train_loader))

        assert images_tensor.shape == (16, 3, 224, 224), "Images shape mismatch!"

        print(f"Images Shape: {images_tensor.shape}")
        print(f"Labels Shape: {labels_tensor.shape}")
        print("DataLoader validation passed!")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
