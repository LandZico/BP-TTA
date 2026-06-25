import torch.nn as nn
import torch.nn.functional as F
from .base_adapter import BaseAdapter 


class Tent(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super().__init__(cfg, model, optimizer) 
        self.update_steps = cfg.ADAPTER.TENT.UPDATE_STEPS 
        self._configure_bn_only_trainable()

    def configure_model(self, model):
        for param in model.parameters():
            param.requires_grad = False
        
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                if hasattr(m, "weight"):
                    m.weight.requires_grad = True
                if hasattr(m, "bias"):
                    m.bias.requires_grad = True
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
        
        model.train()
        return model  

    def _configure_bn_only_trainable(self):
        for param in self.model.parameters():
            param.requires_grad = False
        
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                if hasattr(m, "weight"):
                    m.weight.requires_grad = True
                if hasattr(m, "bias"):
                    m.bias.requires_grad = True
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

        self.model.train()

    def forward_and_adapt(self, x):
        for _ in range(self.update_steps):
            output = self.model(x)
            entropy = -(F.softmax(output, dim=1) * F.log_softmax(output, dim=1)).sum(dim=1).mean()
            
            self.optimizer.zero_grad()  
            entropy.backward()          
            self.optimizer.step()       
        return output

    def __call__(self, x):
        return self.forward_and_adapt(x)