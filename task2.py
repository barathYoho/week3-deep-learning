import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Task 2 - PyTorch Training Pipeline

data = load_breast_cancer()
X = data.data
y = data.target
print("Dataset shape:", X.shape)
print("Target shape:", y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
class CsvDataset(Dataset):

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

train_data = CsvDataset(X_train, y_train)
val_data = CsvDataset(X_val, y_val)

train_loader = DataLoader(
    train_data,
    batch_size=32,
    shuffle=True
)
val_loader = DataLoader(
    val_data,
    batch_size=32,
    shuffle=False
)

print("\nTraining batches:", len(train_loader))
print("Validation batches:", len(val_loader))

class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()

        self.layer1 = nn.Linear(30, 64)
        self.batch1 = nn.BatchNorm1d(64)
        self.layer2 = nn.Linear(64, 32)
        self.batch2 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.batch1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.batch2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        return x
model = MLP()
params = sum(p.numel() for p in model.parameters())
print("\nMODEL SUMMARY")
print(model)
print("Total parameters:", params)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 40
patience = 8
train_losses = []
val_accuracies = []
best_accuracy = 0
best_epoch = 0
waiting = 0
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for features, labels in train_loader:
        labels = labels.view(-1, 1)
        outputs = model(features)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(features)
    average_loss = total_loss / len(train_data)
    train_losses.append(average_loss)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for features, labels in val_loader:
            outputs = model(features)
            predictions = (outputs >= 0).int().view(-1)
            correct += (predictions == labels.int()).sum().item()
            total += len(labels)
    accuracy = correct / total
    val_accuracies.append(accuracy)
    print(
        f"Epoch {epoch + 1}: "
        f"Loss: {average_loss:.4f}, "
        f"Validation Accuracy: {accuracy:.4f}"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_epoch = epoch + 1
        waiting = 0
        torch.save(model.state_dict(), "task2_model.pth")
    else:
        waiting += 1

    if waiting >= patience:
        print("\nEarly stopping!")
        break
print("\nTRAINING RESULTS")
print("Best validation accuracy:", round(best_accuracy, 4))
print("Best epoch:", best_epoch)

plt.figure(figsize=(9, 5))
plt.plot(train_losses, label="Training Loss")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Value")
plt.title("Training Results")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("task2_training_curve.png")
plt.show()
print("\nSAVING AND LOADING MODEL")

new_model = MLP()
new_model.load_state_dict(
    torch.load("task2_model.pth", weights_only=True)
)
new_model.eval()
correct = 0
total = 0

with torch.no_grad():
    for features, labels in val_loader:
        outputs = new_model(features)

        predictions = (outputs >= 0).int().view(-1)

        correct += (predictions == labels.int()).sum().item()
        total += len(labels)

loaded_accuracy = correct / total
print("Original model accuracy:", round(best_accuracy, 4))
print("Reloaded model accuracy:", round(loaded_accuracy, 4))
print("Accuracy identical:", np.isclose(best_accuracy, loaded_accuracy))

print("\nLOGISTIC REGRESSION")
logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(X_train, y_train)
predictions = logistic_model.predict(X_val)
logistic_accuracy = accuracy_score(y_val, predictions)
print("PyTorch MLP accuracy:", round(loaded_accuracy, 4))
print("Logistic Regression accuracy:", round(logistic_accuracy, 4))
print("\nTask 2 completed successfully!")
