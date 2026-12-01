
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import json

from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    "best_model.pth", map_location=device
)

model = models.mobilenet_v3_small(weights=None)

model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features, 2
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

def get_predictions(folder):

    data = datasets.ImageFolder(
        folder, transform=transform
    )

    assert data.class_to_idx == checkpoint["class_to_idx"]

    loader = DataLoader(
        data, batch_size=32, shuffle=False
    )

    probabilities = []
    labels = []

    with torch.no_grad():
        for images, targets in loader:

            outputs = model(images.to(device))

            probs = torch.softmax(
                outputs, dim=1
            )[:, 1]

            probabilities.extend(probs.cpu().numpy())
            labels.extend(targets.numpy())

    return np.array(probabilities), np.array(labels)


def calculate_metrics(probs, labels, threshold):

    predictions = (probs >= threshold).astype(int)

    matrix = confusion_matrix(
        labels, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    apcer = fp / (tn + fp)
    bpcer = fn / (tp + fn)

    accuracy = (tp + tn) / len(labels)

    return accuracy, apcer, bpcer, matrix


val_probs, val_labels = get_predictions("dataset/val")

best_threshold = 0.5
best_score = float("inf")

for threshold in np.arange(0.30, 0.91, 0.05):

    accuracy, apcer, bpcer, matrix = calculate_metrics(
        val_probs, val_labels, threshold
    )

    score = 2 * apcer + bpcer

    if score < best_score:
        best_score = score
        best_threshold = float(threshold)

test_probs, test_labels = get_predictions("dataset/test")

accuracy, apcer, bpcer, matrix = calculate_metrics(
    test_probs, test_labels, best_threshold
)

print("\nFINAL TEST RESULTS")
print("Test images:", len(test_labels))
print(f"Threshold: {best_threshold:.2f}")
print(f"Accuracy: {accuracy*100:.2f}%")
print(f"APCER: {apcer*100:.2f}%")
print(f"BPCER: {bpcer*100:.2f}%")

print("\nConfusion Matrix:")
print(matrix)

results = {
    "threshold": round(best_threshold, 2),
    "test_images": len(test_labels),
    "accuracy": float(accuracy),
    "apcer": float(apcer),
    "bpcer": float(bpcer),
    "confusion_matrix": matrix.tolist(),
    "validation_accuracy": checkpoint["val_accuracy"]
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["FAKE", "REAL"]
)

display.plot(cmap="Blues")

plt.title("Face Liveness Detection - Test Results")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

