import torch.nn as nn
from torchvision import models


def resnet18_cifar_stem(backbone: nn.Module) -> None:
    backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    backbone.maxpool = nn.Identity()
    nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")


def build_frozen_resnet18_imagenet() -> nn.Module:
    """Standard ResNet-18 (224×224 RGB) for Waterbirds / ImageNet-style inputs."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    return m


def build_frozen_resnet18_cifar() -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    resnet18_cifar_stem(m)
    m.fc = nn.Identity()
    for p in m.parameters():
        p.requires_grad = False
    m.eval()
    return m
