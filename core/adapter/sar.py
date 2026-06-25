import logging
import math
import numpy as np
import torch
import torch.nn as nn
from .base_adapter import BaseAdapter

logger = logging.getLogger(__name__)

@torch.no_grad()
def update_ema(ema, new_data, alpha=0.9):
    """Update exponential moving average."""
    if ema is None:
        return new_data
    else:
        return alpha * ema + (1 - alpha) * new_data

class SAR(BaseAdapter):
    """
    SAR: Sharpness-Aware and Reliable entropy minimization for test-time adaptation.
    Paper: https://openreview.net/pdf?id=g2YraF75Tj
    """
    
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer)
        self.cfg = cfg
        self.model = self.configure_model(model)
        
        # SAR hyperparameters
        num_classes = cfg.CORRUPTION.NUM_CLASS
        self.margin_e0 = math.log(num_classes) * 0.40
        self.reset_constant_em = cfg.ADAPTER.SAR.RESET_CONSTANT_EM
        self.ema = None
        
        # Collect parameters
        params, names = self.collect_params(self.model)
        
        # Setup SAM optimizer (SAR always uses SAM, not the passed optimizer)
        self.optimizer = self.setup_optimizer(cfg, params)
        
        # Save initial state for reset
        self.model_states, self.optimizer_state = self.copy_model_and_optimizer()
        
        logger.info(f"SAR initialized with margin_e0={self.margin_e0:.4f}, "
                   f"reset_constant_em={self.reset_constant_em}")
    
    def setup_optimizer(self, cfg, params):
        if "vit_" in cfg.MODEL.ARCH or "swin_" in cfg.MODEL.ARCH:
            logger.info("Using transformer-specific learning rate 0.001 for SAR")
            return SAM(params, torch.optim.SGD, lr=0.001, momentum=cfg.OPTIM.MOMENTUM)
        else:
            return SAM(params, torch.optim.SGD, lr=cfg.OPTIM.LR, momentum=cfg.OPTIM.MOMENTUM)
    
    def configure_model(self, model: nn.Module):
        """Configure model for SAR."""
        model.eval()
        model.requires_grad_(False)
        
        # Enable gradients for normalization layers
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            elif isinstance(m, nn.BatchNorm1d):
                m.train()
                m.requires_grad_(True)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                m.requires_grad_(True)
        
        return model
    
    def collect_params(self, model):
        """
        Collect normalization layer parameters for adaptation.
        Skip top layers (layer4 for ResNets, blocks 9-11 for ViT).
        """
        params = []
        names = []
        
        for nm, m in model.named_modules():
            # Skip top layers for adaptation
            if 'layer4' in nm:
                continue
            if any(x in nm for x in ['blocks.9', 'blocks.10', 'blocks.11']):
                continue
            if 'norm.' in nm or nm == 'norm':
                continue
            
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np}")
        
        logger.info(f"SAR collected {len(params)} parameters from normalization layers")
        return params, names
    
    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        """
        Forward and adapt using SAR's sharpness-aware reliable entropy minimization.
        """
        # Zero gradients
        optimizer.zero_grad()
        
        # First forward pass
        outputs = model(batch_data)
        
        # Filter reliable samples (first time)
        entropys = self.softmax_entropy(outputs)
        filter_ids_1 = torch.where(entropys < self.margin_e0)
        entropys_filtered = entropys[filter_ids_1]
        
        # First loss and backward
        loss = entropys_filtered.mean(0)
        loss.backward()
        
        # First step: climb to local maximum (SAM first step)
        optimizer.first_step(zero_grad=True)
        
        # Second forward pass (at perturbed weights)
        entropys2 = self.softmax_entropy(model(batch_data))
        entropys2 = entropys2[filter_ids_1]
        
        # Filter again at perturbed position
        filter_ids_2 = torch.where(entropys2 < self.margin_e0)
        loss_second = entropys2[filter_ids_2].mean(0)
        
        # Update EMA for model recovery
        if not np.isnan(loss_second.item()):
            self.ema = update_ema(self.ema, loss_second.item())
        
        # Second backward and update
        loss_second.backward()
        optimizer.second_step(zero_grad=True)
        
        # Model recovery: reset if EMA is too low
        if self.ema is not None and self.ema < self.reset_constant_em:
            logger.info(f"EMA ({self.ema:.4f}) < reset threshold ({self.reset_constant_em}), "
                       f"resetting model")
            self.reset_model()
        
        return outputs
    
    @staticmethod
    def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
        """Entropy of softmax distribution from logits."""
        return -(x.softmax(1) * x.log_softmax(1)).sum(1)
    
    def reset_model(self):
        """Reset model and optimizer to initial state."""
        if self.model_states is None or self.optimizer_state is None:
            raise Exception("Cannot reset without saved model/optimizer state")
        
        self.load_model_and_optimizer()
        self.ema = None
        logger.info("Model and optimizer reset to initial state")
    
    def copy_model_and_optimizer(self):
        """Copy model and optimizer states."""
        from copy import deepcopy
        model_state = deepcopy(self.model.state_dict())
        optimizer_state = deepcopy(self.optimizer.state_dict())
        return model_state, optimizer_state
    
    def load_model_and_optimizer(self):
        """Load saved model and optimizer states."""
        self.model.load_state_dict(self.model_states, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)

class SAM(torch.optim.Optimizer):
    # from https://github.com/davda54/sam
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups
