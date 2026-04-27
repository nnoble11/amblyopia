import argparse
import json

import torch
from torch.utils.data import DataLoader, Subset

from analysis.accuracy import (
    evaluate_accuracy,
    evaluate_accuracy_with_all_perturbations,
    evaluate_accuracy_with_perturbation,
)
from data.stl10_loader import StereoSTL10
from models.ventral_stream_cnn import VentralStreamCNN
from perturbations import Perturbations


LAYERS = ['v1', 'v2', 'v4', 'it']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='ventral_cnn.pth')
    parser.add_argument('--batch-size', type=int, default=500)
    parser.add_argument('--data-root', type=str, default='./data')
    parser.add_argument('--output', type=str, default='perturbation_results.json')
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--frac', type=float, default=0.3)
    parser.add_argument('--sigma', type=float, default=0.1)
    parser.add_argument('--p', type=float, default=2.0)
    parser.add_argument('--k', type=float, default=0.5)
    parser.add_argument('--subset', type=int, default=0)
    parser.add_argument('--single-layer', type=str, default=None)
    parser.add_argument('--single-pert', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_set = StereoSTL10(split='test', root=args.data_root)
    if args.subset > 0:
        test_set = Subset(test_set, range(min(args.subset, len(test_set))))
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    model = VentralStreamCNN(use_feedback=False).to(device)
    state_dict = torch.load(args.weights, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    perturbations = Perturbations(
        gamma=args.gamma,
        frac=args.frac,
        sigma=args.sigma,
        p=args.p,
        k=args.k,
    )

    pert_funcs = {
        'rcg': perturbations.rcg,
        'noise': perturbations.add_noise,
        'sharpen': perturbations.sharpen_weights,
    }

    if args.single_layer or args.single_pert:
        pert_name = args.single_pert or 'rcg'
        layer = args.single_layer or 'v1'
        print(f"Running single combo: {pert_name} on {layer}")
        acc = evaluate_accuracy_with_perturbation(model, test_loader, pert_funcs[pert_name], layer, device)
        result = {pert_name: {layer: acc}}
        with open(args.output, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"Accuracy: {acc:.4f}")
        return

    baseline = evaluate_accuracy(model, test_loader, device)
    print(f"Baseline accuracy: {baseline:.4f}")

    results = {'baseline': baseline}

    for pert_name, pert_func in pert_funcs.items():
        print(f"Running {pert_name} perturbation across layers...")
        results[pert_name] = {}
        for layer in LAYERS:
            acc = evaluate_accuracy_with_perturbation(model, test_loader, pert_func, layer, device)
            results[pert_name][layer] = acc
            print(f"  {layer}: {acc:.4f}")
        acc = evaluate_accuracy_with_perturbation(model, test_loader, pert_func, 'all', device)
        results[pert_name]['all'] = acc
        print(f"  all: {acc:.4f}")

    print("Running combined perturbations across layers...")
    results['all'] = {}
    for layer in LAYERS + ['all']:
        acc = evaluate_accuracy_with_all_perturbations(model, test_loader, pert_funcs, layer, device)
        results['all'][layer] = acc
        print(f"  {layer}: {acc:.4f}")

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.output}")


if __name__ == '__main__':
    main()
