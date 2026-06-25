import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.jit
import logging
from copy import deepcopy
import torchvision.transforms as transforms
from .transforms import Clip, ColorJitterPro, GaussianNoise
from .base_adapter import BaseAdapter
from collections import defaultdict

def get_tta_transforms(dataset, gaussian_std: float=0.005, soft=False):
    img_shape = (32, 32, 3) if "cifar" in dataset else (224, 224, 3)
    n_pixels = img_shape[0]

    clip_min, clip_max = 0.0, 1.0

    p_hflip = 0.5

    tta_transforms = transforms.Compose([
        Clip(0.0, 1.0),
        ColorJitterPro(
            brightness=[0.8, 1.2] if soft else [0.6, 1.4],
            contrast=[0.85, 1.15] if soft else [0.7, 1.3],
            saturation=[0.75, 1.25] if soft else [0.5, 1.5],
            hue=[-0.03, 0.03] if soft else [-0.06, 0.06],
            gamma=[0.85, 1.15] if soft else [0.7, 1.3]
        ),
        transforms.Pad(padding=int(n_pixels / 2), padding_mode='edge'),
        transforms.RandomAffine(
            degrees=[-8, 8] if soft else [-15, 15],
            translate=(1/16, 1/16),
            scale=(0.95, 1.05) if soft else (0.9, 1.1),
            shear=None,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0
        ),
        transforms.GaussianBlur(kernel_size=5, sigma=[0.001, 0.25] if soft else [0.001, 0.5]),
        transforms.CenterCrop(size=n_pixels),
        transforms.RandomHorizontalFlip(p=p_hflip),
        GaussianNoise(0, gaussian_std),
        Clip(clip_min, clip_max)
    ])
    return tta_transforms

class PALM(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.base_lr = self.optimizer.param_groups[0]['lr']
        self.betas = self.optimizer.param_groups[0]['betas']
        self.weight_decay = self.optimizer.param_groups[0]['weight_decay']
        self.transforms = get_tta_transforms(self.dataset_name)
        self.eps = 1e-8

        self.trainable_dict = {k: v for k, v in self.model.named_parameters() if v.requires_grad}
        self.exp_sens = {np: 0.0 for np in self.trainable_dict.keys()}
        self.grad_weight = {np: 0.0 for np in self.trainable_dict.keys()}

        self.num_classes = cfg.CORRUPTION.NUM_CLASS
        self.beta_3 = cfg.ADAPTER.PALM.BETA3
        self.threshold = cfg.ADAPTER.PALM.THRESH
        self.temp = cfg.ADAPTER.PALM.TEMP
        self.lambd = cfg.ADAPTER.PALM.LAMBDA

    def forward(self, x):
        for _ in range(self.steps):
            outputs = self.forward_and_adapt(x)
        return outputs

    @torch.enable_grad()
    def forward_and_adapt(self, imgs):
        logsoftmax = nn.LogSoftmax(dim=-1)

        conf = {}
        device = imgs.device

        logits = self.model(imgs)
        logits_aug = self.model(self.transforms(imgs))

        self.model.zero_grad()
        uniform_dist = torch.ones((imgs.shape[0], self.num_classes)).to(device)  # uniform distribution
        logits_copy = logits / self.temp  # temperature scaling
        loss = torch.mean(torch.sum(-uniform_dist * logsoftmax(logits_copy), dim=-1))  # KL divergence ~ Cross-entropy
        loss.backward(retain_graph=True)

        for n, p in self.trainable_dict.items():
            layer_grad = p.grad.data
            score = torch.norm(layer_grad, p=1).cpu().numpy()  # score for each layer
            if score <= self.threshold:
                conf[n] = layer_grad  # if score is less than threshold, then the layer is considered as uncertain

        for np, param in self.trainable_dict.items():
            if np in conf:
                sens = (param.data * conf[np]).abs()  # sensitivity
                self.exp_sens[np] = (self.beta_3 * self.exp_sens[np]) + (
                            1 - self.beta_3) * sens  # moving average of sensitivity
                uncertainty = (sens - self.exp_sens[np]).abs()  # uncertainty
                self.grad_weight[np] = uncertainty

        params = []
        for k, v in self.grad_weight.items():
            u_value = v
            step_size = (u_value + self.eps) / (self.exp_sens[k] + self.eps)  # learning rate importance
            step_size = step_size.mean().item() if isinstance(step_size, torch.Tensor) \
                else 0.0
            params.append({"params": self.trainable_dict[k],
                           "lr": self.base_lr * step_size,
                           "betas": self.betas,
                           "weight_decay": self.weight_decay})


        self.optimizer = torch.optim.Adam(params)
        self.optimizer.zero_grad()
        loss = entropy_minmization(logits) + self.lambd * consistency(logits, logits_aug)
        loss.backward()
        self.optimizer.step()
        return logits

    def collect_params(self, model):
        params = []
        names = []
        for nm, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm, nn.Conv2d)):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    def configure_model(self, model):
        model.eval()
        model.requires_grad_(False)
        for nm, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm, nn.GroupNorm)):
                m.train()
                m.requires_grad_(True)
            elif isinstance(m, nn.Conv2d):
                m.train()
                m.requires_grad_(True)
        return model

    @staticmethod
    def check_model(model):
        """Check model for compatability with law."""
        is_training = model.training
        assert is_training, "law needs train mode: call model.train()"


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1).mean()


@torch.jit.script
def consistency(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Consistency loss between two softmax distributions."""
    return -(x.softmax(1) * y.log_softmax(1)).sum(1).mean()


def entropy_minmization(outputs, e_margin=0.4):
    """Calculate entropy of the output of a batch of images.
    """
    entropys = -(outputs.softmax(1) * outputs.log_softmax(1)).sum(1)
    filter_ids_1 = torch.where(entropys < e_margin)
    entropys = entropys[filter_ids_1]
    ent = entropys.mean(0)
    return ent