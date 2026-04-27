from perturbations.contrast_gain import rcg
from perturbations.noise_injection import add_noise
from perturbations.weight_sharpening import sharpen_weights


class Perturbations:
    def __init__(self, gamma, frac, sigma, p, k):
        self.gamma = gamma
        self.frac = frac
        self.sigma = sigma
        self.p = p
        self.k = k

    def rcg(self, x):
        return rcg(x, self.gamma, self.frac)

    def add_noise(self, x):
        return add_noise(x, self.sigma, self.k, self.frac)

    def sharpen_weights(self, x):
        return sharpen_weights(x, self.p, self.frac)
