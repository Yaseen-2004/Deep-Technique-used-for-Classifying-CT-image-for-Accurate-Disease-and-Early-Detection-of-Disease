import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(data_dir, batch_size=32):

    # ---------------- TRANSFORMS ----------------

    # TRAIN (with augmentation)
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),

        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),

        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # VALIDATION & TEST (NO augmentation)
    val_test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((224, 224)),

        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # ---------------- DATASETS ----------------

    train_path = os.path.join(data_dir, "train")
    val_path = os.path.join(data_dir, "val")
    test_path = os.path.join(data_dir, "test")

    train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_path, transform=val_test_transform)
    test_dataset = datasets.ImageFolder(test_path, transform=val_test_transform)

    # ---------------- LOADERS ----------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # ---------------- DEBUG INFO ----------------

    print("Classes:", train_dataset.classes)
    print("Train Size:", len(train_dataset))
    print("Validation Size:", len(val_dataset))
    print("Test Size:", len(test_dataset))

    return train_loader, val_loader, test_loader