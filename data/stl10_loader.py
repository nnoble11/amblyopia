import torch
import torchvision
from torch.utils.data import Dataset
from torchvision import transforms


class StereoSTL10(Dataset):
    def __init__(self, split='train', root='./data'):
        transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.ToTensor()
        ])
        self.data = torchvision.datasets.STL10(root=root,
                                               split=split,
                                               download=True,
                                               transform=transform)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        left_eye = img
        right_eye = torch.roll(img, shifts=4, dims=2)
        return left_eye, right_eye, label
