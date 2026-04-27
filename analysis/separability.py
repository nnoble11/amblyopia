import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.svm import LinearSVC

from analysis import PerturbationVisualizer


def linear_svm(activations, labels, cross_validation=False):
    B = activations.shape[0]
    X = activations.view(B, -1).cpu().numpy()
    y = labels.cpu().numpy()

    if cross_validation:
        clf = LinearSVC(max_iter=5000)
        scores = cross_val_score(clf, X, y, cv=5)
        return float(scores.mean())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    clf = LinearSVC().fit(X_train, y_train)
    return float(clf.score(X_test, y_test))


def fisher_criterion(activations, labels, gamma=1.0, sigma=0.0):
    unique_classes = torch.unique(labels)
    num_classes = len(unique_classes)

    scaled = gamma * activations

    class_means = []
    class_vars = []
    for c in unique_classes:
        x_c = scaled[labels == c]
        class_means.append(x_c.mean(dim=0))
        class_vars.append(x_c.var(dim=0))

    J_total = 0.0
    count = 0
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            mean_diff = class_means[i] - class_means[j]
            numerator = (mean_diff ** 2).sum().item()
            total_var = class_vars[i] + class_vars[j] + 2 * sigma ** 2
            denominator = total_var.sum().item()
            if denominator > 0:
                J_total += numerator / denominator
                count += 1

    return J_total / count if count > 0 else 0.0


class LinearSeparabilityVisualizer(PerturbationVisualizer):
    def calculate_metric(self, activation):
        return linear_svm(activation, self.labels, cross_validation=True)

    @property
    def metric_name(self):
        return "Acc"


class FisherVisualizer(PerturbationVisualizer):
    def calculate_metric(self, activation):
        return fisher_criterion(activation, self.labels)

    @property
    def metric_name(self):
        return "Fisher Separability"

    def fisher_heatmap(self, pert_type, target_layer, noise_iters=1, graph=True):
        def _calc_matrix(activations, labels):
            unique_classes = torch.unique(labels)
            n_classes = len(unique_classes)
            matrix = np.zeros((n_classes, n_classes))
            for i in range(n_classes):
                for j in range(i + 1, n_classes):
                    mask_i = labels == unique_classes[i]
                    mask_j = labels == unique_classes[j]
                    mask_pair = mask_i | mask_j
                    pair_activations = activations[mask_pair]
                    pair_labels = labels[mask_pair]
                    val = fisher_criterion(pair_activations, pair_labels)
                    matrix[i, j] = val
                    matrix[j, i] = val
            return matrix

        if pert_type == 'noise':
            fisher_matrices = []
            for layer_idx in range(len(self.layers)):
                layer_sum = np.zeros((10, 10))
                for _ in range(noise_iters):
                    activations = self._get_perturbation_activations('noise', target_layer)
                    layer_sum += _calc_matrix(activations[layer_idx], self.labels)
                    del activations
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                fisher_matrices.append(layer_sum / noise_iters)
        else:
            activations = self._get_perturbation_activations(pert_type, target_layer)
            fisher_matrices = [_calc_matrix(act, self.labels) for act in activations]
            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if graph:
            fig, axes = plt.subplots(1, len(self.layers), figsize=(16, 4))
            for i, (layer_name, matrix) in enumerate(zip(self.layers, fisher_matrices)):
                df = pd.DataFrame(matrix)
                sns.heatmap(df, ax=axes[i], cmap='viridis', square=True,
                            fmt='.2f',
                            xticklabels=list(range(10)),
                            yticklabels=list(range(10)))
                axes[i].set_title(f'{layer_name.upper()}')
                axes[i].set_xlabel('Class Index')
                if i == 0:
                    axes[i].set_ylabel('Class Index')
            plt.suptitle(f'Fisher Criterion: {pert_type.title()} applied to {target_layer.upper()}')
            plt.tight_layout()
            plt.show()
            plt.close()

        return {layer: matrix for layer, matrix in zip(self.layers, fisher_matrices)}

    def fisher_difference_heatmap(self, pert_type, target_layer, noise_iters=1, graph=True):
        perturbed = self.fisher_heatmap(pert_type, target_layer, noise_iters, graph=False)
        baseline = self.fisher_heatmap('none', target_layer, graph=False)

        difference = {layer: perturbed[layer] - baseline[layer] for layer in self.layers}

        if graph:
            fig, axes = plt.subplots(1, len(self.layers), figsize=(16, 4))
            for i, layer_name in enumerate(self.layers):
                df = pd.DataFrame(difference[layer_name])
                sns.heatmap(df, ax=axes[i], cmap='RdBu_r', center=0, square=True,
                            fmt='.2f',
                            xticklabels=list(range(10)),
                            yticklabels=list(range(10)))
                axes[i].set_title(f'{layer_name.upper()}')
                axes[i].set_xlabel('Class Index')
                if i == 0:
                    axes[i].set_ylabel('Class Index')
            plt.suptitle(f'Fisher Difference: {pert_type.title()} (Layer {target_layer.upper()} perturbed)')
            plt.tight_layout()
            plt.show()
            plt.close()

        return difference
