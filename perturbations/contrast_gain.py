import torch


def rcg(x, gamma, frac):
    B, C, H, W = x.shape
    num_to_perturb = int(frac * C)
    if num_to_perturb == 0:
        return x

    idx = torch.randperm(C, device=x.device)[:num_to_perturb]
    mask_c = torch.zeros(C, device=x.device)
    mask_c[idx] = 1.0
    mask_c = mask_c.view(1, C, 1, 1)

    return x * (1 - mask_c) + (x * gamma) * mask_c
