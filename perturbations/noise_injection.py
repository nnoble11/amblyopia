import torch
import torch.nn.functional as F


def add_noise(x, sigma, k, frac):
    num_filters = x.shape[1]
    noise_mask = (torch.rand(num_filters, device=x.device) < frac).float()
    noise_mask = noise_mask.view(1, num_filters, 1, 1)

    noise = torch.randn_like(x) * sigma
    noise = noise * noise_mask
    return F.relu(x + k * noise)
