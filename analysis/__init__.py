from abc import ABC, abstractmethod
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

from perturbations import Perturbations


class PerturbationVisualizer(ABC):
    def __init__(self, model, input_data, pert_v1, pert_v2, pert_v4, pert_it):
        self.model = model
        self.layers = ['v1', 'v2', 'v4', 'it']
        self.conv_attrs = {'v1': 'v1_conv', 'v2': 'v2_conv', 'v4': 'v4_conv', 'it': 'it_conv'}
        self.pert_modules = {'v1': pert_v1, 'v2': pert_v2, 'v4': pert_v4, 'it': pert_it}

        self.input_data = input_data
        self.labels = input_data[2]

        self.original_weights = {}
        for layer in self.layers:
            conv_attr = self.conv_attrs[layer]
            if layer == 'v1':
                conv_layer = getattr(self.model, conv_attr)
            else:
                conv_layer = getattr(self.model, conv_attr)[0]
            self.original_weights[layer] = conv_layer.weight.clone()

    @abstractmethod
    def calculate_metric(self, activation):
        pass

    @property
    @abstractmethod
    def metric_name(self):
        pass

    def _reset_model_weights(self):
        for layer in self.layers:
            conv_attr = self.conv_attrs[layer]
            if layer == 'v1':
                conv_layer = getattr(self.model, conv_attr)
            else:
                conv_layer = getattr(self.model, conv_attr)[0]
            conv_layer.weight.data = self.original_weights[layer]

    def _get_perturbation_activations(self, pert_type, layer, pert_strength=None, frac=0.3):
        left_eye = self.input_data[0]
        right_eye = self.input_data[1]

        with torch.no_grad():
            if pert_type == 'rcg':
                if pert_strength is not None:
                    pert = Perturbations(0.5, frac, 0, 0, 0)
                    return self.model.forward_progressive(left_eye, right_eye, pert.rcg, layer)
                return self.model.forward_progressive(left_eye, right_eye, self.pert_modules[layer].rcg, layer)

            if pert_type == 'noise':
                if pert_strength is not None:
                    pert = Perturbations(0, frac, 0.5, 0, pert_strength)
                    return self.model.forward_progressive(left_eye, right_eye, pert.add_noise, layer)
                return self.model.forward_progressive(left_eye, right_eye, self.pert_modules[layer].add_noise, layer)

            if pert_type == 'sharpen':
                conv_attr = self.conv_attrs[layer]
                if layer == 'v1':
                    conv_layer = getattr(self.model, conv_attr)
                else:
                    conv_layer = getattr(self.model, conv_attr)[0]

                if pert_strength is not None:
                    pert = Perturbations(0, frac, 0, pert_strength, 0)
                    sharpened = pert.sharpen_weights(conv_layer.weight)
                else:
                    sharpened = self.pert_modules[layer].sharpen_weights(conv_layer.weight)

                conv_layer.weight.data = sharpened
                activations = self.model.forward_progressive(left_eye, right_eye)
                self._reset_model_weights()
                return activations

            if pert_type == 'all':
                if pert_strength is not None:
                    pert_obj = Perturbations(0.5, frac, 0.5, pert_strength, pert_strength)
                else:
                    pert_obj = self.pert_modules[layer]

                conv_attr = self.conv_attrs[layer]
                if layer == 'v1':
                    conv_layer = getattr(self.model, conv_attr)
                else:
                    conv_layer = getattr(self.model, conv_attr)[0]
                sharpened = pert_obj.sharpen_weights(conv_layer.weight)
                conv_layer.weight.data = sharpened

                activations = self.model.forward_progressive(left_eye, right_eye, pert_obj.rcg, layer)
                target_idx = self.layers.index(layer)
                activations[target_idx] = pert_obj.add_noise(activations[target_idx])

                self._reset_model_weights()
                return activations

            if pert_type == 'none':
                return self.model.forward_progressive(left_eye, right_eye)

            raise ValueError(f"Unknown pert_type: {pert_type}")

    def _process_noise_with_averaging(self, layer, noise_iters, pert_strength=None, frac=0.3):
        metric_sums = np.zeros(len(self.layers))
        for _ in range(noise_iters):
            activations = self._get_perturbation_activations('noise', layer, pert_strength, frac)
            metric_sums += np.array([self.calculate_metric(act) for act in activations])
            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return list(metric_sums / noise_iters)

    def _graph_heatmap(self, df, pert, difference=False):
        if difference:
            sns.heatmap(df, annot=True, cmap='RdBu_r', center=0, fmt=".2f")
            title = f"{self.metric_name} Difference: Perturbation {pert}"
        else:
            sns.heatmap(df, annot=True, cmap="YlOrRd", fmt=".2f")
            title = f"{self.metric_name}: Perturbation {pert}"

        plt.title(title)
        plt.xlabel(f'{self.metric_name} Per Layer')
        plt.ylabel('Layer Perturbation Applied')
        plt.tight_layout()
        plt.show()
        plt.close()

    def heatmap(self, pert_type, noise_iters=1, graph=True):
        metric_matrix = []
        for layer in self.layers:
            if pert_type == 'noise':
                metrics_list = self._process_noise_with_averaging(layer, noise_iters)
                metrics_list.append(mean(metrics_list))
                metric_matrix.append(metrics_list)
                continue

            activations = self._get_perturbation_activations(pert_type, layer)
            metrics_list = [self.calculate_metric(act) for act in activations]
            metrics_list.append(mean(metrics_list))
            metric_matrix.append(metrics_list)

            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for i, metrics_list in enumerate(metric_matrix):
            for j in range(i):
                metrics_list[j] = None

        metric_df = pd.DataFrame(metric_matrix)
        metric_df.loc[len(metric_df)] = [None, None, None, None, mean(np.diag(metric_df))]
        index = self.layers + ['v1 + v2 + v4 + it']
        metric_df.index = index
        metric_df.columns = index

        if graph:
            self._graph_heatmap(metric_df, pert_type, difference=False)

        return metric_df

    def difference_heatmap(self, pert_type, graph=True):
        perturbed_matrix = self.heatmap(pert_type, graph=False)
        baseline_matrix = self.heatmap('none', graph=False)
        difference_df = perturbed_matrix - baseline_matrix

        if graph:
            self._graph_heatmap(difference_df, pert_type, difference=True)

        return difference_df

    def lineplot(self, pert_type, layer, pert_range, frac=0.3, noise_iters=1):
        pert_values = np.arange(pert_range[0], pert_range[1], (pert_range[1] - pert_range[0]) / 10)

        metric_lines = []
        for value in pert_values:
            if pert_type == 'noise':
                metrics_list = self._process_noise_with_averaging(layer, noise_iters, value, frac)
                metrics_list.append(mean(metrics_list))
                metric_lines.append(metrics_list)
                continue

            activations = self._get_perturbation_activations(pert_type, layer, value, frac)
            metrics_list = [self.calculate_metric(act) for act in activations]
            metrics_list.append(mean(metrics_list))
            metric_lines.append(metrics_list)

            del activations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        metric_array = np.array(metric_lines)

        data_for_plot = []
        for i, value in enumerate(pert_values):
            for j, layer_name in enumerate(['V1', 'V2', 'V4', 'IT', 'V1+V2+V4+IT']):
                data_for_plot.append({'Perturbation_Strength': value, 'Layer': layer_name, self.metric_name: metric_array[i, j]})

        plot_df = pd.DataFrame(data_for_plot)

        sns.lineplot(data=plot_df, x='Perturbation_Strength', y=self.metric_name, hue='Layer', marker=True, linewidth=2.5)
        plt.title(f'{self.metric_name} vs {pert_type.title()} Perturbation (Layer {layer.upper()} perturbed)')
        plt.tight_layout()
        plt.show()
        plt.close()

    def bar_comparison(self, noise_iters=1):
        data = {}
        perturbation_types = ['none', 'rcg', 'noise', 'sharpen', 'all']

        for layer in self.layers:
            layer_metrics = []
            for pert_type in perturbation_types:
                if pert_type == 'noise':
                    metrics_list = self._process_noise_with_averaging(layer, noise_iters)
                    layer_idx = self.layers.index(layer)
                    layer_metric = metrics_list[layer_idx]
                else:
                    activations = self._get_perturbation_activations(pert_type, layer)
                    layer_idx = self.layers.index(layer)
                    layer_metric = self.calculate_metric(activations[layer_idx])
                    del activations
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                layer_metrics.append(layer_metric)
            data[layer] = layer_metrics

        layers = list(data.keys())
        n_layers = len(layers)
        n_bars = len(perturbation_types)
        index = np.arange(n_layers)
        bar_width = 0.15
        colors = ['blue', 'orange', 'green', 'red', 'purple']

        for i, pert_type in enumerate(perturbation_types):
            vals = [data[layer][i] for layer in layers]
            plt.bar(index + i * bar_width, vals, bar_width, label=pert_type.title(), color=colors[i])

        plt.xlabel('Layer')
        plt.ylabel(self.metric_name)
        plt.title(f'{self.metric_name} Across Perturbations by Layer')
        plt.xticks(index + bar_width * (n_bars - 1) / 2, [layer.upper() for layer in layers])
        plt.legend()
        plt.tight_layout()
        plt.show()
        plt.close()

        return data
