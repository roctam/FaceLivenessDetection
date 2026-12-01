
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

train_data = datasets.ImageFolder(
    "dataset/train", transform=train_transform
)

val_data = datasets.ImageFolder(
    "dataset/val", transform=val_transform
)

train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=32, shuffle=False
)

print("Classes:", train_data.class_to_idx)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Unfreeze final three feature blocks
for block in model.features[-3:]:
    for param in block.parameters():
        param.requires_grad = True

# Replace classification layer
model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features, 2
)

for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0003
)

epochs = 12
best_accuracy = -1

for epoch in range(epochs):

    model.train()

    # Keep frozen feature blocks in evaluation mode
    for block in model.features[:-3]:
        block.eval()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    train_accuracy = 100 * correct / total

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            val_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {running_loss/total:.4f} | "
        f"Train: {train_accuracy:.2f}% | "
        f"Val: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_data.class_to_idx,
            "val_accuracy": best_accuracy
        }, "best_model.pth")

        print("Best model saved!")

print("Training completed.")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
