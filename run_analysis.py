import argparse

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from analysis.entropy import EntropyVisualizer
from analysis.rsa import RSAVisualizer
from analysis.separability import FisherVisualizer, LinearSeparabilityVisualizer
from data.stl10_loader import StereoSTL10
from models.ventral_stream_cnn import VentralStreamCNN
from perturbations import Perturbations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='ventral_cnn.pth')
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--noise-iters', type=int, default=5)
    parser.add_argument('--subset', type=int, default=0)
    parser.add_argument('--no-display', action='store_true')
    args = parser.parse_args()

    if args.no_display:
        matplotlib.use('Agg')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_set = StereoSTL10(split='test', root=args.data_root)
    if args.subset > 0:
        test_set = Subset(test_set, range(min(args.subset, len(test_set))))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = VentralStreamCNN(use_feedback=False).to(device)
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    right_eye, left_eye, labels = next(iter(test_loader))
    right_eye = right_eye.to(device)
    left_eye = left_eye.to(device)
    labels = labels.to(device)
    sample_input = (right_eye, left_eye, labels)

    pert_v1 = Perturbations(gamma=0.8, frac=0.3, sigma=0.1, p=2, k=1)
    pert_v2 = Perturbations(gamma=0.8, frac=0.3, sigma=0.1, p=2, k=1)
    pert_v4 = Perturbations(gamma=0.6, frac=0.3, sigma=0.15, p=1.8, k=1)
    pert_it = Perturbations(gamma=0.5, frac=0.3, sigma=0.2, p=2, k=1)

    print("Running entropy analysis...")
    entropy_vis = EntropyVisualizer(model, sample_input, pert_v1, pert_v2, pert_v4, pert_it)
    for pert_type in ['none', 'rcg', 'noise', 'sharpen', 'all']:
        iters = args.noise_iters if pert_type == 'noise' else 1
        entropy_vis.heatmap(pert_type, noise_iters=iters)
    for pert_type in ['rcg', 'noise', 'sharpen', 'all']:
        entropy_vis.difference_heatmap(pert_type)
    for layer in ['v1', 'v2', 'v4', 'it']:
        entropy_vis.lineplot('rcg', layer, [0, 1])
        entropy_vis.lineplot('noise', layer, [0, 10], noise_iters=args.noise_iters)
        entropy_vis.lineplot('sharpen', layer, [0, 20])
        entropy_vis.lineplot('all', layer, [0, 20])

    print("Running linear separability analysis...")
    sep_vis = LinearSeparabilityVisualizer(model, sample_input, pert_v1, pert_v2, pert_v4, pert_it)
    for pert_type in ['none', 'rcg', 'noise', 'sharpen', 'all']:
        iters = args.noise_iters if pert_type == 'noise' else 1
        sep_vis.heatmap(pert_type, noise_iters=iters)
    for pert_type in ['rcg', 'noise', 'sharpen', 'all']:
        sep_vis.difference_heatmap(pert_type)
    for layer in ['v1', 'v2', 'v4', 'it']:
        sep_vis.lineplot('rcg', layer, [0, 1])
        sep_vis.lineplot('noise', layer, [0, 10], noise_iters=args.noise_iters)
        sep_vis.lineplot('sharpen', layer, [0, 20])
        sep_vis.lineplot('all', layer, [0, 20])
    sep_vis.bar_comparison()

    print("Running Fisher analysis...")
    fisher_vis = FisherVisualizer(model, sample_input, pert_v1, pert_v2, pert_v4, pert_it)
    for pert_type in ['rcg', 'noise', 'sharpen', 'all']:
        fisher_vis.fisher_difference_heatmap(pert_type, 'v2')
    for layer in ['v1', 'v2', 'v4', 'it']:
        for pert_type in ['none', 'rcg', 'noise', 'sharpen', 'all']:
            iters = args.noise_iters if pert_type == 'noise' else 1
            fisher_vis.fisher_heatmap(pert_type, layer, noise_iters=iters)
        fisher_vis.lineplot('rcg', layer, [0, 1])
        fisher_vis.lineplot('noise', layer, [0, 10], noise_iters=args.noise_iters)
        fisher_vis.lineplot('sharpen', layer, [0, 20])
        fisher_vis.lineplot('all', layer, [0, 20])

    print("Running RSA analysis...")
    rsa_vis = RSAVisualizer(model, sample_input, pert_v1, pert_v2, pert_v4, pert_it)
    for pert_type in ['rcg', 'noise', 'sharpen', 'all']:
        rsa_vis.rsa_difference_heatmap(pert_type, 'v2')
    for layer in ['v1', 'v2', 'v4', 'it']:
        for pert_type in ['none', 'rcg', 'noise', 'sharpen', 'all']:
            rsa_vis.rsa_heatmap(pert_type, layer)


if __name__ == '__main__':
    main()
