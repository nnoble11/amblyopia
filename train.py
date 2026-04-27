import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from data.stl10_loader import StereoSTL10
from models.ventral_stream_cnn import VentralStreamCNN


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for left, right, labels in loader:
        left, right, labels = left.to(device), right.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(left, right)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    return running_loss / len(loader), correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for left, right, labels in loader:
            left, right, labels = left.to(device), right.to(device), labels.to(device)
            outputs = model(left, right)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return running_loss / len(loader), correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--alpha', type=float, default=0.7)
    parser.add_argument('--use-feedback', action='store_true')
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--save-path', type=str, default='ventral_cnn.pth')
    parser.add_argument('--subset', type=int, default=0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_set = StereoSTL10(split='train', root=args.data_root)
    test_set = StereoSTL10(split='test', root=args.data_root)

    if args.subset > 0:
        train_set = Subset(train_set, range(min(args.subset, len(train_set))))
        test_set = Subset(test_set, range(min(args.subset, len(test_set))))

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = VentralStreamCNN(alpha=args.alpha, use_feedback=args.use_feedback).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        print(f"Epoch {epoch + 1}: train_loss={train_loss:.4f} test_loss={test_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    torch.save(model.state_dict(), args.save_path)
    print(f"Saved weights to {args.save_path}")


if __name__ == '__main__':
    main()
