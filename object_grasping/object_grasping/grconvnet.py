"""GR-ConvNet3 (Kumra et al., IROS 2020), as in github.com/skumra/robotic-grasping.

The RGB-only checkpoints released with Grasp-Anything (Vuong et al., ICRA 2024,
github.com/Fsoft-AIC/Grasp-Anything) are whole pickled modules. They are unpickled with the
weights-only unpickler, which accepts only the classes allowlisted below, and their state dict
is copied into the network defined here, so no code from the checkpoint is executed.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        return self.bn2(self.conv2(x)) + x_in


class GenerativeResnet(nn.Module):
    """Maps a 224x224 image to per-pixel grasp quality, cos 2θ, sin 2θ and width maps."""

    def __init__(self, input_channels=3, channel_size=32, prob=0.1):
        super().__init__()
        c = channel_size
        self.conv1 = nn.Conv2d(input_channels, c, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(c * 2)
        self.conv3 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(c * 4)
        for i in range(1, 6):
            setattr(self, f'res{i}', ResidualBlock(c * 4))
        self.conv4 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1,
                                        output_padding=1)
        self.bn4 = nn.BatchNorm2d(c * 2)
        self.conv5 = nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=2,
                                        output_padding=1)
        self.bn5 = nn.BatchNorm2d(c)
        self.conv6 = nn.ConvTranspose2d(c, c, kernel_size=9, stride=1, padding=4)
        self.pos_output = nn.Conv2d(c, 1, kernel_size=2)
        self.cos_output = nn.Conv2d(c, 1, kernel_size=2)
        self.sin_output = nn.Conv2d(c, 1, kernel_size=2)
        self.width_output = nn.Conv2d(c, 1, kernel_size=2)
        self.dropout_pos = nn.Dropout(prob)
        self.dropout_cos = nn.Dropout(prob)
        self.dropout_sin = nn.Dropout(prob)
        self.dropout_wid = nn.Dropout(prob)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.res5(self.res4(self.res3(self.res2(self.res1(x)))))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.conv6(x)
        return (self.pos_output(self.dropout_pos(x)), self.cos_output(self.dropout_cos(x)),
                self.sin_output(self.dropout_sin(x)), self.width_output(self.dropout_wid(x)))


class _PickledGenerativeResnet(nn.Module):
    pass


class _PickledResidualBlock(nn.Module):
    pass


def load_pickle(path):
    """Unpickle a Grasp-Anything GR-ConvNet3 checkpoint without running its code."""
    allowed = [
        (_PickledGenerativeResnet, 'inference.models.grconvnet3.GenerativeResnet'),
        (_PickledResidualBlock, 'inference.models.grasp_model.ResidualBlock'),
        nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d, nn.Dropout, set,
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, weights_only=True, map_location='cpu')


def load(path):
    model = GenerativeResnet()
    model.load_state_dict(load_pickle(path).state_dict())
    return model.eval()
