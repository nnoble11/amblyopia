import torch
import torch.nn as nn
import torch.nn.functional as F


class VentralStreamCNN(nn.Module):
    def __init__(self, alpha=0.7, use_feedback=False):
        super(VentralStreamCNN, self).__init__()
        self.alpha = alpha
        self.use_feedback = use_feedback

        self.lgn_conv = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.v1_conv = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.disparity_conv = nn.Conv2d(16, 16, kernel_size=3, padding=1)

        self.v2_conv = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.v4_conv = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.it_conv = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.fc = nn.Linear(256 * 6 * 6, 10)

        self.feedback_it_to_v2 = nn.Conv2d(256, 64, kernel_size=1)
        self.feedback_v4_to_v1 = nn.Conv2d(128, 16, kernel_size=1)

    def forward(self, left_eye, right_eye):
        left_lgn = self.lgn_conv(left_eye)
        right_lgn = self.lgn_conv(right_eye)

        left_v1 = F.relu(self.v1_conv(left_lgn))
        right_v1 = F.relu(self.v1_conv(right_lgn))
        v1 = self.alpha * left_v1 + (1 - self.alpha) * right_v1

        disparity = torch.abs(left_v1 - right_v1)
        disparity = F.relu(self.disparity_conv(disparity))

        combined = torch.cat([v1, disparity], dim=1)

        v2 = F.relu(self.v2_conv(combined))
        v4 = F.relu(self.v4_conv(v2))
        it = F.relu(self.it_conv(v4))

        if self.use_feedback:
            v2 = v2 + F.interpolate(self.feedback_it_to_v2(it),
                                    size=v2.shape[2:],
                                    mode='bilinear',
                                    align_corners=False)
            v1 = v1 + F.interpolate(self.feedback_v4_to_v1(v4),
                                    size=v1.shape[2:],
                                    mode='bilinear',
                                    align_corners=False)
            combined = torch.cat([v1, disparity], dim=1)
            v2 = F.relu(self.v2_conv(combined))
            v4 = F.relu(self.v4_conv(v2))
            it = F.relu(self.it_conv(v4))

        flat = it.view(it.size(0), -1)
        return self.fc(flat)

    def forward_progressive(self, left_eye, right_eye, perturbation_fn=None, layer_to_perturb=None):
        left_lgn = self.lgn_conv(left_eye)
        right_lgn = self.lgn_conv(right_eye)

        left_v1 = F.relu(self.v1_conv(left_lgn))
        right_v1 = F.relu(self.v1_conv(right_lgn))

        if perturbation_fn and layer_to_perturb and ('v1' in layer_to_perturb or layer_to_perturb == 'v1' or layer_to_perturb == 'all'):
            left_v1 = perturbation_fn(left_v1)
            right_v1 = perturbation_fn(right_v1)

        v1 = self.alpha * left_v1 + (1 - self.alpha) * right_v1

        disparity = torch.abs(left_v1 - right_v1)
        disparity = F.relu(self.disparity_conv(disparity))

        combined = torch.cat([v1, disparity], dim=1)

        v2 = F.relu(self.v2_conv(combined))
        if perturbation_fn and layer_to_perturb and ('v2' in layer_to_perturb or layer_to_perturb == 'v2' or layer_to_perturb == 'all'):
            v2 = perturbation_fn(v2)

        v4 = F.relu(self.v4_conv(v2))
        if perturbation_fn and layer_to_perturb and ('v4' in layer_to_perturb or layer_to_perturb == 'v4' or layer_to_perturb == 'all'):
            v4 = perturbation_fn(v4)

        it = F.relu(self.it_conv(v4))
        if perturbation_fn and layer_to_perturb and ('it' in layer_to_perturb or layer_to_perturb == 'it' or layer_to_perturb == 'all'):
            it = perturbation_fn(it)

        return [v1, v2, v4, it]
