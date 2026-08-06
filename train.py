import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from models.cnn_model import LungCNN
from dataloader import get_dataloaders
from sklearn.metrics import confusion_matrix, classification_report


def train_model(data_dir):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader = get_dataloaders(data_dir)

    model = LungCNN(num_classes=3).to(device)

    # ✅ CLASS WEIGHTS (fix imbalance)
    class_weights = torch.tensor([2.5, 1.0, 1.2]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_val_acc = 0
    epochs = 20

    # ✅ For graph
    train_acc_list = []
    val_acc_list = []

    # ---------------- TRAINING ----------------
    for epoch in range(epochs):

        # TRAIN
        model.train()
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        train_acc_list.append(train_acc)

        # VALIDATION
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total
        val_acc_list.append(val_acc)

        print(f"Epoch {epoch+1}")
        print(f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        print("-"*30)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")

    print("Training Finished")

    # ---------------- TESTING ----------------
    model.load_state_dict(torch.load("best_model.pth"))
    model.eval()

    correct, total = 0, 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (preds == labels).sum().item()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = 100 * correct / total
    print(f"\nTest Accuracy: {test_acc:.2f}%")

    # ---------------- CONFUSION MATRIX ----------------
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

    # ---------------- CLASSIFICATION REPORT ----------------
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

    # ---------------- GRAPH ----------------
    plt.figure()
    plt.plot(train_acc_list, label='Train Accuracy')
    plt.plot(val_acc_list, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.legend()
    plt.show()