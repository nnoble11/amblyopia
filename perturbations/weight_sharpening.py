import torch


def sharpen_weights(x, p, frac):
    out_dim = x.shape[0]
    sharpen_mask = (torch.rand(out_dim, device=x.device) < frac)
    view_shape = (out_dim,) + (1,) * (x.dim() - 1)
    sharpen_mask = sharpen_mask.view(view_shape)

    x_sharp = x * torch.abs(x) ** (p - 1)
    return torch.where(sharpen_mask, x_sharp, x)
