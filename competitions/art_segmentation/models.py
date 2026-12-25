from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from features import CHANNELS


def resize(x, shape):
    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


class Conv(nn.Sequential):
    def __init__(self, channels_in, channels_out, kernel=3, stride=1):
        super().__init__(
            nn.Conv2d(channels_in, channels_out, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.SiLU(inplace=True),
        )


class Residual(nn.Module):
    def __init__(self, channels_in, channels_out, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            Conv(channels_in, channels_out, stride=stride),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
        )
        self.skip = (nn.Identity() if channels_in == channels_out and stride == 1 else
                     nn.Sequential(
                         nn.Conv2d(channels_in, channels_out, 1, stride, bias=False),
                         nn.BatchNorm2d(channels_out),
                     ))

    def forward(self, x):
        return F.silu(self.branch(x) + self.skip(x))


class Presence(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(channels, classes),
        )

    def forward(self, x):
        return self.fc(torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1))


class DenseDino(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.rgb = nn.Sequential(Conv(3, 24, stride=2), Conv(24, 32, stride=2))
        half = CHANNELS // 2
        self.middle = Conv(half, 64, kernel=1)
        self.last = Conv(half, 96, kernel=1)
        self.context = nn.Sequential(Conv(160, 96), Residual(96, 96), nn.Dropout2d(0.10))
        self.detail = nn.Sequential(Conv(128, 48), Residual(48, 48))
        self.mask = nn.Conv2d(48, classes + 1, 1)
        self.presence = Presence(96, classes)

    def forward(self, images, features):
        middle, last = features.chunk(2, dim=1)
        context = self.context(torch.cat((self.middle(middle), self.last(last)), dim=1))
        rgb = self.rgb(images)
        detail = self.detail(torch.cat((resize(context, rgb.shape[-2:]), rgb), dim=1))
        return self.mask(detail), self.presence(context)


class TunedDino(nn.Module):
    def __init__(self, decoder, reference_encoder):
        super().__init__()
        self.decoder = decoder
        self.blocks = deepcopy(reference_encoder.blocks[10:12]).float().requires_grad_(True)
        self.norm = deepcopy(reference_encoder.norm).float().requires_grad_(True)

    def forward(self, images, prefix):
        middle, cut = prefix.chunk(2, dim=-1)
        last = self.norm(self.blocks(cut))
        dense = torch.cat((middle[:, 1:], last[:, 1:]), dim=-1).transpose(1, 2)
        grid = images.shape[-1] // 14
        return self.decoder(images, dense.reshape(-1, CHANNELS, grid, grid))


class ScratchUNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.stem = Conv(3, 24, stride=2)
        self.stage4 = nn.Sequential(Residual(24, 32, 2), Residual(32, 32))
        self.stage8 = nn.Sequential(Residual(32, 64, 2), Residual(64, 64))
        self.stage16 = nn.Sequential(Residual(64, 112, 2), Residual(112, 112))
        self.stage32 = nn.Sequential(Residual(112, 176, 2), Residual(176, 176), nn.Dropout2d(0.10))
        self.up16 = Conv(176 + 112, 96)
        self.up8 = Conv(96 + 64, 64)
        self.up4 = nn.Sequential(Conv(64 + 32, 48), Residual(48, 48))
        self.mask = nn.Conv2d(48, classes + 1, 1)
        self.presence = Presence(176, classes)

    def forward(self, images, features=None):
        low = self.stage4(self.stem(images))
        mid = self.stage8(low)
        deep = self.stage16(mid)
        context = self.stage32(deep)
        up = self.up16(torch.cat((resize(context, deep.shape[-2:]), deep), dim=1))
        up = self.up8(torch.cat((resize(up, mid.shape[-2:]), mid), dim=1))
        up = self.up4(torch.cat((resize(up, low.shape[-2:]), low), dim=1))
        return self.mask(up), self.presence(context)


def build_model(architecture, classes):
    return {"dino": DenseDino, "scratch": ScratchUNet}[architecture](classes)
