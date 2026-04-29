import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from model import ResNet, PlainCNN

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["airplane","automobile","bird","cat","deer",
           "dog","frog","horse","ship","truck"]


def get_test_loader():
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_set = torchvision.datasets.CIFAR10("./data", train=False,
                                             download=True, transform=transform)
    return DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        preds = model(images).argmax(1)
        correct    += preds.eq(labels).sum().item()
        total      += labels.size(0)
        all_preds  += preds.cpu().tolist()
        all_labels += labels.cpu().tolist()

    return 100.0 * correct / total, all_preds, all_labels


def plot_confusion_matrix(labels, preds, title="Confusion Matrix"):
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(labels, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ','_').lower()}.png", dpi=150)
    plt.show()


def main():
    loader = get_test_loader()

    models_to_eval = [
        ("ResNet-20", ResNet(depth=20)),
        ("ResNet-56", ResNet(depth=56)),
        ("Plain-20",  PlainCNN(depth=20)),
        ("Plain-56",  PlainCNN(depth=56)),
    ]

    print(f"\n{'='*50}")
    print(f"  EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"  {'Model':<20} {'Accuracy':>10} {'Error':>10}")
    print(f"  {'-'*40}")

    for name, model in models_to_eval:
        path = f"checkpoints/{name}_best.pth"
        try:
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model = model.to(DEVICE)
            acc, preds, labels = evaluate(model, loader)
            print(f"  {name:<20} {acc:>9.2f}% {100-acc:>9.2f}%")

            if "ResNet" in name:
                plot_confusion_matrix(labels, preds, title=f"{name} Confusion Matrix")

                # per-class accuracy
                cm = np.zeros((10, 10), dtype=int)
                for t, p in zip(labels, preds):
                    cm[t][p] += 1
                print(f"\n  Per-class accuracy for {name}:")
                for i, cls in enumerate(CLASSES):
                    cls_acc = 100.0 * cm[i,i] / cm[i].sum()
                    print(f"    {cls:<12} {cls_acc:.1f}%")
                print()

        except FileNotFoundError:
            print(f"  {name:<20} checkpoint not found, skipping")

    print(f"{'='*50}")


if __name__ == "__main__":
    main()