import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import os

from train_model import LeNet
from attacks import fgsm_attack, bim_attack, pgd_attack

# --- Config ---
epsilons = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
MAX_SAMPLES = 1000  # limit test samples per epsilon for CPU speed
outdir = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(outdir, exist_ok=True)
MODEL_PATH = os.path.join(outdir, "lenet_mnist.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {device} device", flush=True)

# --- Load model ---
model = LeNet().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.eval()

# --- Load test data (batch_size=1 for per-sample attack, limited subset) ---
test_dataset = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
indices = torch.randperm(len(test_dataset))[:MAX_SAMPLES].tolist()
test_subset = torch.utils.data.Subset(test_dataset, indices)
test_loader = torch.utils.data.DataLoader(test_subset, batch_size=1, shuffle=False)

# Attack methods to compare
attacks = {
    "FGSM": lambda model, img, tgt, eps: fgsm_attack(model, img, tgt, eps),
    "BIM": lambda model, img, tgt, eps: bim_attack(model, img, tgt, eps),
    "PGD": lambda model, img, tgt, eps: pgd_attack(model, img, tgt, eps),
}


def denorm(batch, mean=(0.1307,), std=(0.3081,)):
    mean = torch.tensor(mean).to(device)
    std = torch.tensor(std).to(device)
    return batch * std.view(1, -1, 1, 1) + mean.view(1, -1, 1, 1)


def run_attack(attack_fn, name):
    """Run one attack across all epsilons, return accuracies and example images."""
    accuracies = []
    examples = []  # list of list of (orig_label, adv_label, img_array)

    for eps in epsilons:
        correct = 0
        total = 0
        adv_examples = []

        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            # Only attack samples that are initially classified correctly
            output = model(data)
            init_pred = output.max(1, keepdim=True)[1]
            if init_pred.item() != target.item():
                continue
            total += 1

            # Generate adversarial example
            perturbed = attack_fn(model, data, target, eps)

            # Re-classify
            perturbed_norm = transforms.Normalize((0.1307,), (0.3081,))(perturbed)
            with torch.no_grad():
                final_output = model(perturbed_norm)
            final_pred = final_output.max(1, keepdim=True)[1]

            if final_pred.item() == target.item():
                correct += 1

            # Save a few examples for each epsilon
            if len(adv_examples) < 5:
                img_np = perturbed.squeeze().detach().cpu().numpy()
                adv_examples.append((init_pred.item(), final_pred.item(), img_np))

        acc = correct / total if total > 0 else 0
        accuracies.append(acc)
        examples.append(adv_examples)
        rate = (1 - acc) * 100
        print(f"[{name}] Epsilon: {eps:.2f} | Accuracy: {acc:.4f} | Attack Success Rate: {rate:.2f}%", flush=True)

    return accuracies, examples


# --- Run all attacks ---
results = {}
for name, attack_fn in attacks.items():
    print(f"\n{'=' * 50}\nRunning {name} attack...\n{'=' * 50}", flush=True)
    acc, ex = run_attack(attack_fn, name)
    results[name] = (acc, ex)

# --- Plot: Accuracy vs Epsilon (all three methods) ---
plt.figure(figsize=(8, 6))
markers = {"FGSM": "s-", "BIM": "o-", "PGD": "D-"}
for name in ["FGSM", "BIM", "PGD"]:
    acc, _ = results[name]
    plt.plot(epsilons, acc, markers[name], label=name, linewidth=2, markersize=6)

plt.yticks(np.arange(0, 1.1, step=0.1))
plt.xticks(np.arange(0, 0.35, step=0.05))
plt.title("Model Accuracy vs Epsilon (FGSM vs BIM vs PGD)", fontsize=14)
plt.xlabel("Epsilon", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(outdir, "accuracy_comparison.png"), dpi=200, bbox_inches="tight")
plt.show()
print("\n[Saved] accuracy_comparison.png")

# --- Plot: Adversarial examples grid ---
fig, axes = plt.subplots(len(epsilons), 6, figsize=(14, 2.5 * len(epsilons)))
for i, eps in enumerate(epsilons):
    for j, name in enumerate(["FGSM", "BIM", "PGD"]):
        ex_list = results[name][1][i]
        for k in range(min(2, len(ex_list))):
            col = j * 2 + k
            ax = axes[i, col]
            orig, adv, img = ex_list[k]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"eps={eps:.2f}", fontsize=11)
            if i == 0:
                ax.set_title(f"{name}\n{orig}->{adv}", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(outdir, "adv_examples_grid.png"), dpi=200, bbox_inches="tight")
plt.show()
print("[Saved] adv_examples_grid.png")

# --- Print summary table ---
print("\n" + "=" * 70)
print(f"{'Epsilon':<10}", end="")
for name in ["FGSM", "BIM", "PGD"]:
    print(f"{name + ' Acc':<12}{name + ' ASR':<12}", end="")
print()
print("-" * 70)
for i, eps in enumerate(epsilons):
    print(f"{eps:<10.2f}", end="")
    for name in ["FGSM", "BIM", "PGD"]:
        acc = results[name][0][i]
        asr = (1 - acc) * 100
        print(f"{acc:<12.4f}{asr:<12.2f}%", end="")
    print()
print("=" * 70)
print("ASR = Attack Success Rate (= 1 - Accuracy)")
