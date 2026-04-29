import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import json

from model import ResNet, PlainCNN

# ── config ─────────────────────────────────────────────────────
DEPTH       = 20
NUM_CLASSES = 10
EPOCHS      = 164
BATCH_SIZE  = 128
LR          = 0.1
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"


def get_loaders():
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_set = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=train_transform)
    test_set  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_transform)

    return (DataLoader(train_set, BATCH_SIZE, shuffle=True,  num_workers=2),
            DataLoader(test_set,  BATCH_SIZE, shuffle=False, num_workers=2))


def run_epoch(model, loader, criterion, optimizer, training):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct    += outputs.argmax(1).eq(labels).sum().item()
            total      += images.size(0)

    return total_loss / total, 100.0 * correct / total


def train_model(model, name, train_loader, test_loader):
    """Train one model and return its history."""
    print(f"\n{'='*50}")
    print(f"  Training: {name}")
    params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {params:,}")
    print(f"{'='*50}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR,
                                momentum=0.9, weight_decay=1e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [82, 123], gamma=0.1)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(EPOCHS):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, True)
        val_loss,   val_acc   = run_epoch(model, test_loader,  criterion, None,      False)
        scheduler.step()

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), f"checkpoints/{name}_best.pth")
            star = " ★"
        else:
            star = ""

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:>3}/{EPOCHS}  "
                  f"train {train_loss:.4f}/{train_acc:.1f}%  "
                  f"val {val_loss:.4f}/{val_acc:.1f}%{star}")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

    print(f"  Best accuracy: {best_acc:.2f}%")
    return history, best_acc


# ═══════════════════════════════════════════════════════════════
# COMPARISON PLOT - The key figure from the paper
# ═══════════════════════════════════════════════════════════════
def plot_comparison(results):
    """
    Recreates the key comparison figures from the paper (Fig. 6).
    Shows why ResNet solves the degradation problem.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ── Training Loss ──────────────────────────────────────────
    ax = axes[0][0]
    for name, hist in results.items():
        ax.plot(hist["train_loss"], label=name, linewidth=1.5)
    ax.set_title("Training Loss", fontsize=13)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Validation Loss ────────────────────────────────────────
    ax = axes[0][1]
    for name, hist in results.items():
        ax.plot(hist["val_loss"], label=name, linewidth=1.5)
    ax.set_title("Validation Loss", fontsize=13)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Training Error ─────────────────────────────────────────
    ax = axes[1][0]
    for name, hist in results.items():
        error = [100 - a for a in hist["train_acc"]]
        ax.plot(error, label=name, linewidth=1.5)
    ax.set_title("Training Error (%)", fontsize=13)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Error (%)")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ── Validation Error ───────────────────────────────────────
    ax = axes[1][1]
    for name, hist in results.items():
        error = [100 - a for a in hist["val_acc"]]
        ax.plot(error, label=name, linewidth=1.5)
    ax.set_title("Validation Error (%)", fontsize=13)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Error (%)")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.suptitle("Plain CNN vs ResNet - The Degradation Problem",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("comparison.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("\nSaved → comparison.png")


def print_summary(scores):
    """Print final comparison table."""
    print(f"\n{'='*55}")
    print(f"  FINAL RESULTS SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Model':<25} {'Accuracy':>10} {'Error':>10}")
    print(f"  {'-'*45}")
    for name, acc in scores.items():
        print(f"  {name:<25} {acc:>9.2f}% {100-acc:>9.2f}%")
    print(f"{'='*55}")

    # analysis
    print(f"\n  KEY FINDINGS:")
    names = list(scores.keys())
    accs  = list(scores.values())

    plain_accs  = {n: a for n, a in scores.items() if "Plain" in n}
    resnet_accs = {n: a for n, a in scores.items() if "ResNet" in n}

    if len(plain_accs) >= 2:
        shallow_name = min(plain_accs, key=lambda x: int(x.split("-")[1]))
        deep_name    = max(plain_accs, key=lambda x: int(x.split("-")[1]))
        if plain_accs[deep_name] < plain_accs[shallow_name]:
            print(f"  ✗ Degradation: {deep_name} ({plain_accs[deep_name]:.1f}%) "
                  f"is WORSE than {shallow_name} ({plain_accs[shallow_name]:.1f}%)")
        else:
            print(f"  ✓ No degradation in plain CNNs (shallow depth)")

    for rn, ra in resnet_accs.items():
        depth = rn.split("-")[1]
        pn = f"Plain-{depth}"
        if pn in plain_accs:
            diff = ra - plain_accs[pn]
            print(f"  ✓ {rn} beats {pn} by {diff:.2f}%")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    print(f"Device: {DEVICE}")
    train_loader, test_loader = get_loaders()

    results = {}
    scores  = {}

    # ── Train all models ──────────────────────────────────────
    configs = [
        ("Plain-20",  PlainCNN(depth=20), 20),
        ("ResNet-20", ResNet(depth=20),   20),
        ("Plain-56",  PlainCNN(depth=56), 56),
        ("ResNet-56", ResNet(depth=56),   56),
    ]

    for name, model, depth in configs:
        model = model.to(DEVICE)
        hist, best = train_model(model, name, train_loader, test_loader)
        results[name] = hist
        scores[name]  = best

    # ── Compare ───────────────────────────────────────────────
    print_summary(scores)
    plot_comparison(results)

    # save results
    with open("results.json", "w") as f:
        json.dump({"scores": scores, "history": results}, f)


if __name__ == "__main__":
    main()