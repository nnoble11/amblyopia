import numpy as np
import torch

from analysis import PerturbationVisualizer


def activation_entropy(activations, labels):
    classes = sorted([c.item() for c in torch.unique(labels)])
    _, _, H, W = activations.shape

    class_entropies = []
    for c in classes:
        class_acts = activations[labels == c]
        B, C, _, _ = class_acts.shape
        entropies = []
        for b in range(B):
            for i in range(C):
                flat = class_acts[b, i].view(-1)
                prob = flat / (flat.sum() + 1e-8)
                ent = -torch.sum(prob * torch.log(prob + 1e-8)).item()
                entropies.append(ent)
        class_entropies.append(np.mean(entropies))

    mean_class_entropy = float(np.mean(class_entropies))
    normalized = mean_class_entropy / np.log(H * W)
    return mean_class_entropy, normalized, class_entropies


class EntropyVisualizer(PerturbationVisualizer):
    def calculate_metric(self, activation):
        return activation_entropy(activation, self.labels)[1]

    @property
    def metric_name(self):
        return "Entropy"
