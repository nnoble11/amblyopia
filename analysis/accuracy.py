import torch


def evaluate_accuracy(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for left_eye, right_eye, labels in test_loader:
            left_eye = left_eye.to(device)
            right_eye = right_eye.to(device)
            labels = labels.to(device)
            outputs = model(left_eye, right_eye)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


def evaluate_accuracy_with_perturbation(model, test_loader, perturbation_fn, layer_to_perturb, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for left_eye, right_eye, labels in test_loader:
            left_eye = left_eye.to(device)
            right_eye = right_eye.to(device)
            labels = labels.to(device)
            layer_outputs = model.forward_progressive(left_eye, right_eye, perturbation_fn, layer_to_perturb)
            it_output = layer_outputs[-1]
            flat = it_output.view(it_output.size(0), -1)
            outputs = model.fc(flat)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total


def evaluate_accuracy_with_all_perturbations(model, test_loader, perturbation_funcs, layer_to_perturb, device):
    model.eval()
    correct = 0
    total = 0

    def combined_perturbation(x):
        result = x
        for pert_func in perturbation_funcs.values():
            result = pert_func(result)
        return result

    with torch.no_grad():
        for left_eye, right_eye, labels in test_loader:
            left_eye = left_eye.to(device)
            right_eye = right_eye.to(device)
            labels = labels.to(device)
            layer_outputs = model.forward_progressive(left_eye, right_eye, combined_perturbation, layer_to_perturb)
            it_output = layer_outputs[-1]
            flat = it_output.view(it_output.size(0), -1)
            outputs = model.fc(flat)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total
