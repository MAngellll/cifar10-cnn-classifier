import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import Net

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transforms.ToTensor()
)

x_test = datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transforms.ToTensor()
)
train_loader = DataLoader(x,      batch_size=64, shuffle=True)
test_loader  = DataLoader(x_test, batch_size=64, shuffle=False)

epochs = 100

my_nn = Net().to(device)
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(my_nn.parameters(), lr=0.001)
print(my_nn.parameters())

for epoch in range(epochs):
    my_nn.train()
    loss_train_total = 0
    num_batches = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        pred = my_nn(images)
        loss = criterion(pred, labels)
        loss.backward()
        optimizer.step()
        loss_train_total += loss.item()
        num_batches += 1
    loss_train_media = loss_train_total / num_batches

    my_nn.eval()
    success = 0
    total = 0
    loss_test_total = 0
    num_batches_test = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            pred = my_nn(images)
            loss = criterion(pred, labels)
            loss_test_total += loss.item()
            num_batches_test += 1
            prediction = pred.argmax(1)
            success += (prediction == labels).sum().item()
            total += labels.size(0)
    accuracy = success / total
    loss_test_media = loss_test_total / num_batches_test

    print(f"Epoch {epoch:3d} | loss train: {loss_train_media:.4f} | "
          f"loss test: {loss_test_media:.4f} | acc test: {accuracy:.4f}")

torch.save(my_nn.state_dict(), "cifar10_cnn.pth")
print("\nModelo guardado en mnist_cnn.pth")






