import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from analysis import PerturbationVisualizer


def rsa(activations, labels, num_classes=10):
    classes = list(range(num_classes))

    def cosine(a, b):
        return torch.dot(a, b) / (torch.norm(a) * torch.norm(b) + 1e-8)

    class_means = []
    for c in classes:
        class_acts = activations[labels == c]
        class_means.append(class_acts.mean(dim=0).view(-1))
    class_means = torch.stack(class_means)

    C = len(classes)
    matrix = torch.zeros(C, C, device=class_means.device, dtype=class_means.dtype)
    for i in range(C):
        for j in range(C):
            matrix[i, j] = cosine(class_means[i], class_means[j])

    return matrix


class RSAVisualizer(PerturbationVisualizer):
    def calculate_metric(self, activation):
        matrix = rsa(activation, self.labels)
        mask = ~torch.eye(matrix.size(0), dtype=torch.bool, device=matrix.device)
        return matrix[mask].mean().item()

    @property
    def metric_name(self):
        return "Inter-Class Similarity"

    def rsa_heatmap(self, pert_type, target_layer, noise_iters=1, graph=True):
        if pert_type == 'noise':
            rsa_matrices = []
            for layer_idx in range(len(self.layers)):
                layer_sum = np.zeros((10, 10))
                for _ in range(noise_iters):
                    activations = self._get_perturbation_activations('noise', target_layer)
                    layer_sum += rsa(activations[layer_idx], self.labels).cpu().numpy()
                    del activations
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                rsa_matrices.append(layer_sum / noise_iters)
        else:
            activations = self._get_perturbation_activations(pert_type, target_layer)
            rsa_matrices = [rsa(act, self.labels).cpu().numpy() for act in activations]
            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if graph:
            fig, axes = plt.subplots(1, len(self.layers), figsize=(16, 4))
            for i, (layer_name, matrix) in enumerate(zip(self.layers, rsa_matrices)):
                df = pd.DataFrame(matrix)
                sns.heatmap(df, ax=axes[i], cmap='coolwarm', square=True,
                            fmt='.3f',
                            xticklabels=list(range(10)),
                            yticklabels=list(range(10)))
                axes[i].set_title(f'{layer_name.upper()}')
                axes[i].set_xlabel('Class Index')
                if i == 0:
                    axes[i].set_ylabel('Class Index')
            plt.suptitle(f'RSA Similarity Matrices: {pert_type.title()} applied to {target_layer.upper()}')
            plt.tight_layout()
            plt.show()
            plt.close()

        return {layer: matrix for layer, matrix in zip(self.layers, rsa_matrices)}

    def rsa_difference_heatmap(self, pert_type, target_layer, noise_iters=1, graph=True):
        perturbed = self.rsa_heatmap(pert_type, target_layer, noise_iters, graph=False)
        baseline = self.rsa_heatmap('none', target_layer, graph=False)

        difference = {layer: perturbed[layer] - baseline[layer] for layer in self.layers}

        if graph:
            fig, axes = plt.subplots(1, len(self.layers), figsize=(16, 4))
            for i, layer_name in enumerate(self.layers):
                df = pd.DataFrame(difference[layer_name])
                sns.heatmap(df, ax=axes[i], cmap='RdBu_r', center=0, square=True,
                            fmt='.3f',
                            xticklabels=list(range(10)),
                            yticklabels=list(range(10)))
                axes[i].set_title(f'{layer_name.upper()}')
                axes[i].set_xlabel('Class Index')
                if i == 0:
                    axes[i].set_ylabel('Class Index')
            plt.suptitle(f'RSA Difference: {pert_type.title()} (Layer {target_layer.upper()} perturbed)')
            plt.tight_layout()
            plt.show()
            plt.close()

        return difference
