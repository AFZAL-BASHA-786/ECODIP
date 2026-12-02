"""Stage 3 - Models.

EcoDIP-Net (PDF Sec. 4), three branches that can be switched on/off:
  * Siamese ResNet-18 (shared, ImageNet-pretrained) on RGB T0 / T1
      f_visual = [f1 - f0, |f1 - f0|]                                 1024-d
  * Change-stack stem: 4 conv layers on [dSAR_VV, dSAR_VH, dL*]         128-d
      (the PDF used [dNDVI, dNBR, dSAR]; dNDVI/dNBR need NIR, which would leak the label)
  * Handcrafted head: standardised DIP vector -> FC                     64-d
  * Fusion: concat -> Dropout(0.5) -> Dense(128) -> ReLU -> 3-way softmax
"""
import torch
import torch.nn as nn
import torchvision

_LAYERS = ["conv1", "layer1", "layer2", "layer3", "layer4"]


class ChangeStem(nn.Module):
    def __init__(self, in_ch, out_dim=128):
        super().__init__()
        chans = [in_ch, 32, 64, 128, out_dim]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=False),
                       nn.BatchNorm2d(chans[i + 1]), nn.ReLU(inplace=True)]
            if i < 3:
                layers.append(nn.MaxPool2d(2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).mean((2, 3))


class EcoDIPNet(nn.Module):
    def __init__(self, n_change=3, n_hand=0, use_rgb=True, use_change=True, use_hand=True,
                 freeze_until="layer2", n_classes=3, pretrained=True):
        super().__init__()
        self.use_rgb, self.use_change = use_rgb, use_change and n_change > 0
        self.use_hand = use_hand and n_hand > 0
        dim = 0
        if self.use_rgb:
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet18(weights=w)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.frozen = []
            if freeze_until:
                upto = _LAYERS.index(freeze_until)
                mods = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4][:upto + 1]
                for m in mods:
                    for p in m.parameters():
                        p.requires_grad = False
                self.frozen = mods
            dim += 1024
        if self.use_change:
            self.change = ChangeStem(n_change, 128)
            dim += 128
        if self.use_hand:
            self.hand = nn.Sequential(nn.Linear(n_hand, 64), nn.ReLU(inplace=True))
            dim += 64
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(dim, 128), nn.ReLU(inplace=True),
                                  nn.Linear(128, n_classes))

    def train(self, mode=True):
        super().train(mode)
        if self.use_rgb:
            for m in self.frozen:          # keep frozen BatchNorm statistics fixed
                m.eval()
        return self

    def backbone(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))

    def forward(self, x0=None, x1=None, c=None, h=None, return_maps=False):
        parts, maps = [], None
        if self.use_rgb:
            a0, a1 = self.backbone(x0), self.backbone(x1)
            f0, f1 = a0.mean((2, 3)), a1.mean((2, 3))
            parts += [f1 - f0, (f1 - f0).abs()]
            maps = (a0, a1)
        if self.use_change:
            parts.append(self.change(c))
        if self.use_hand:
            parts.append(self.hand(h))
        logits = self.head(torch.cat(parts, 1))
        return (logits, maps) if return_maps else logits
