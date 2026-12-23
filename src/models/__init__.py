from .resnet_cifar import ResNet34CIFAR, resnet34_cifar
from .mobilenetv2_cifar import MobileNetV2CIFAR, mobilenetv2_cifar
from .shufflenetv2_cifar import ShuffleNetV2CIFAR, shufflenetv2_cifar


def build_model(arch: str, num_classes: int, image_size: int = 32):
    """Factory for teacher and student architectures."""
    arch_l = arch.lower()
    if arch_l == "resnet34":
        return resnet34_cifar(num_classes=num_classes, image_size=image_size)
    if arch_l == "mobilenetv2":
        return mobilenetv2_cifar(num_classes=num_classes, image_size=image_size)
    if arch_l in ("shufflenetv2", "shufflenetv2_x1_0"):
        return shufflenetv2_cifar(num_classes=num_classes, image_size=image_size)
    raise ValueError(f"Unsupported architecture: {arch}")


__all__ = [
    "ResNet34CIFAR",
    "resnet34_cifar",
    "MobileNetV2CIFAR",
    "mobilenetv2_cifar",
    "ShuffleNetV2CIFAR",
    "shufflenetv2_cifar",
    "build_model",
]
