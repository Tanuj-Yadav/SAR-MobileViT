import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_data_loaders
from model_mobilevit import get_mobilevit_model

# Paths
train_dir = "MSTAR_Train"
test_dir = "MSTAR_Test"
batch_size = 16
epochs = 10
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load data
train_loader, _, class_names = get_data_loaders(train_dir, test_dir, batch_size)

# Load model
model = get_mobilevit_model(num_classes=len(class_names)).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# Training loop
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss:.4f}")

# Save model
torch.save(model.state_dict(), "mobilevit_mstar.pth")
