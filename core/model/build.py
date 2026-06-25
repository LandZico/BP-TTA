from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model
import torchvision.models as tv_models
from torchvision.models import ResNet50_Weights,Wide_ResNet50_2_Weights,ResNeXt50_32X4D_Weights



def build_model(cfg):
    dataset = cfg.CORRUPTION.DATASET.lower()

    if dataset in ["cifar10", "cifar100"]:
        base_model = load_model(
            cfg.MODEL.ARCH,
            cfg.CKPT_DIR,
            dataset,
            ThreatModel.corruptions
        ).cuda()

    elif dataset == "imagenet":
        base_model = build_imagenet_torchvision_model(
            cfg.MODEL.ARCH
        ).cuda()

    else:
        raise NotImplementedError(f"Unknown dataset: {dataset}")

    return base_model


def build_imagenet_torchvision_model(arch: str):
    arch = arch.lower()

    if arch in ["resnet50", "r50"]:
        model = tv_models.resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V1
        )

    elif arch in ["wide_resnet50", "wide_resnet50_2", "wrn50"]:
        model = tv_models.wide_resnet50_2(
            weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1
        )

    elif arch in ["resnext50", "resnext50_32x4d", "rnxt50"]:
        model = tv_models.resnext50_32x4d(
            weights=ResNeXt50_32X4D_Weights.IMAGENET1K_V1
        )

    else:
        raise ValueError(f"Unsupported ImageNet torchvision model: {arch}")

    return model.eval()

