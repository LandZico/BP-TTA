import logging
import torch
import torch.nn as nn
import json
import os
from copy import deepcopy
from tqdm import tqdm
from .base_adapter import BaseAdapter
from ..utils.utils import set_named_submodule, get_named_submodule

logger = logging.getLogger(__name__)


def batch_norm(mean, var, X, weight, bias, eps):
    X_hat = (X - mean) / torch.sqrt(var + eps)
    Y = weight * X_hat + bias
    means = torch.mean(Y.clone(), dim=(2, 3))
    vars = torch.mean((Y.clone() - means.unsqueeze(2).unsqueeze(3)) ** 2, dim=(2, 3))
    return Y, (means, vars)


class MyBatchNorm(nn.Module):
    def __init__(self, bn_init: nn.BatchNorm2d, datta_alpha=0.5):
        super().__init__()
        
        try:
            num_features = bn_init.num_features
        except AttributeError:
            num_features = bn_init.num_feature

        self.register_buffer("running_mean", bn_init.running_mean.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))
        self.register_buffer("running_var", bn_init.running_var.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))

        self.weight = nn.Parameter(bn_init.weight.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))
        self.bias = nn.Parameter(bn_init.bias.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))

        self.eps = 1e-5
        self.register_buffer("weight_init", bn_init.weight.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))
        self.register_buffer("bias_init", bn_init.bias.clone().detach().unsqueeze(0).unsqueeze(-1).unsqueeze(-1))
        self.register_buffer("mu", torch.ones(1, num_features, 1, 1))
        self.register_buffer("sigma", torch.zeros(1, num_features, 1, 1))

        self.stat = None
        self.reset_mean = True
        self.alpha = datta_alpha

    def reset_statistic(self):
        self.reset_mean = True

    def set_alpha(self, alpha):
        self.reset_mean = True
        self.alpha = alpha

    def forward(self, X):
        if self.reset_mean:
            self.reset_mean = False
            alpha = self.alpha
            self.mu.data = (1 - alpha) * torch.mean(X, dim=(0, 2, 3), keepdim=True).clone() + alpha * self.running_mean.data.clone()
            self.sigma.data = (1 - alpha) * torch.mean((X - self.mu) ** 2, dim=(0, 2, 3), keepdim=True).clone() + alpha * self.running_var.data.clone()

        Y, self.stat = batch_norm(self.mu, self.sigma, X, self.weight, self.bias, eps=self.eps)
        return Y


class DATTA(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(DATTA, self).__init__(cfg, model, optimizer)
        self.alpha = cfg.ADAPTER.DATTA.ALPHA
        self.theta = cfg.ADAPTER.DATTA.THETA
        self.stat_outputs = {}
        self.loss_list = []
        self.window = []
        self.counter = 0
        self.signal = False
        
        self.W_s = round(cfg.ADAPTER.DATTA.WINDOW_SHORT * 40 / cfg.TEST.BATCH_SIZE)
        self.W_l = round(cfg.ADAPTER.DATTA.WINDOW_LONG * 40 / cfg.TEST.BATCH_SIZE)
        self.tau = cfg.ADAPTER.DATTA.TAU
        
        # Source distribution path
        dir_source_distri = "./ckpt/source_distribution/"
        self.path_source_distri = os.path.join(
            dir_source_distri, 
            f"{cfg.CORRUPTION.DATASET.split('_')[0]}_{cfg.MODEL.ARCH}.json"
        )
        
        if os.path.exists(self.path_source_distri):
            with open(self.path_source_distri) as file:
                self.source_distri = json.load(file)
        else:
            logger.info("Pre-computing source distribution statistics...")
            self.precompute_source_distri(cfg)
            with open(self.path_source_distri) as file:
                self.source_distri = json.load(file)

        self.model_states, self.optimizer_state = self.copy_model_and_optimizer()

    @torch.no_grad()
    def precompute_source_distri(self, cfg):
        def avg_batch(data, layer=0):
            result = {'means': [], 'vars': []}
            for name in ['means', 'vars']:
                result[name] = [sum(values) / len(values) for values in zip(*data[name][layer])]
            return result

        # Build source data loader
        from core.data import get_source_loader
        source_dataset, source_loader = get_source_loader(
            cfg.CORRUPTION.DATASET,
            root_dir=cfg.DATA_DIR,
            batch_size=64
        )
        
        avg_per_batch = {'means': [], 'vars': []}
        
        for data_package in tqdm(source_loader, desc="Computing source distribution"):
            x, _ = data_package
            x = x.cuda()
            
            # Reset statistics
            for m in self.model.modules():
                if isinstance(m, MyBatchNorm):
                    m.reset_statistic()
            
            _ = self.model(x)
            stat = list(self.stat_outputs.values())
            
            stats = [item for pair in stat for item in pair]
            for i in range(len(stats)):
                stats[i] = stats[i].cpu().tolist()
            
            stats_one_batch = {'means': [], 'vars': []}
            for i, stat in enumerate(stats):
                if i % 2 == 0:
                    stats_one_batch['means'].append(stat)
                else:
                    stats_one_batch['vars'].append(stat)
            
            for i in range(len(stats_one_batch['means'])):
                result = avg_batch(stats_one_batch, i)
                if len(avg_per_batch['means']) == len(stats) / 2:
                    avg_per_batch['means'][i] += result['means']  
                    avg_per_batch['vars'][i] += result['vars']
                else:
                    avg_per_batch['means'].append(result['means'])
                    avg_per_batch['vars'].append(result['vars'])
        
        # Average over all batches
        num_batches = len(source_loader)
        avg_all_batch = {'means': [], 'vars': []}
        for layer in range(len(avg_per_batch['means'])):
            result = avg_batch(stats_one_batch, layer) 
            if len(stats_one_batch['means']) == len(stats) / 2:
                avg_all_batch['means'].append(result['means'])
                avg_all_batch['vars'].append(result['vars'])
        
        # Save to file
        os.makedirs(os.path.dirname(self.path_source_distri), exist_ok=True)
        with open(self.path_source_distri, 'w') as f:
            json.dump({"stats": avg_all_batch}, f, indent=4)

    def get_stat_output(self, name):
        def hook(module, input, output):
            self.stat_outputs[name] = module.stat
        return hook

    def configure_model(self, model: nn.Module):
        # Replace BatchNorm with MyBatchNorm
        normlayer_names = []
        for name, sub_module in model.named_modules():
            if isinstance(sub_module, nn.BatchNorm2d) or isinstance(sub_module, nn.BatchNorm1d):
                normlayer_names.append(name)
        
        for name in normlayer_names:
            bn_layer = get_named_submodule(model, name)
            custom_bn = MyBatchNorm(bn_layer, datta_alpha=self.cfg.ADAPTER.DATTA.ALPHA)
            set_named_submodule(model, name, custom_bn)
        
        # Attach hooks
        for name, module in model.named_modules():
            if isinstance(module, MyBatchNorm):
                module.register_forward_hook(self.get_stat_output(name))
        
        # Set requires_grad
        model.train()
        model.requires_grad_(False)
        for m in model.modules():
            if isinstance(m, MyBatchNorm):
                m.weight.requires_grad = True
                m.bias.requires_grad = True
        
        return model

    def reset_model(self):
        """Reset BN statistics"""
        for m in self.model.modules():
            if isinstance(m, MyBatchNorm):
                m.reset_statistic()

    @torch.enable_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        # Forward pass
        outputs = model(batch_data)
        stat = list(self.stat_outputs.values())
        
        # Confidence threshold filtering
        confidence = torch.softmax(outputs, dim=1)
        outputs_above_threshold = []
        for j in range(confidence.shape[0]):
            if torch.max(confidence[j]) > self.theta:
                outputs_above_threshold.append(outputs[j])
        
        # Compute loss
        loss_stat = self.stat_loss(stat, self.source_distri['stats'])
        
        if len(outputs_above_threshold) != 0:
            outputs_above_threshold = torch.stack(outputs_above_threshold)
            loss_em = self.softmax_entropy(outputs_above_threshold).mean(0)
            loss = loss_stat + loss_em
        else:
            loss = loss_stat
        
        # Domain shift detection
        self.signal, self.loss_list, self.window = self.shift_detector(
            self.loss_list, self.window, loss_stat.item()
        )
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        if self.signal:
            logger.info('Reset BN layers by domain shift detection.')
            with torch.no_grad():
                self.load_model_and_optimizer()
                self.reset_model()
                _ = model(batch_data)
        
        self.stat_outputs = {}
        return outputs

    def shift_detector(self, loss_list, window, loss_stat):
        length = self.W_l
        length_win = self.W_s
        tau = self.tau
        
        if len(loss_list) < length:
            loss_list.append(loss_stat)
            if len(window) < length_win:
                window.append(loss_stat)
            else:
                window.pop(0)
                window.append(loss_stat)
            return False, loss_list, window
        else:
            avg_loss = sum(loss_list) / len(loss_list)
            avg_window = sum(window) / len(window)
            
            if (avg_window - avg_loss) > avg_loss * (tau - 1):
                self.counter += 1
                if self.counter == 1:
                    loss_list = [loss_stat]
                    window = [loss_stat]
                    self.counter = 0
                    return True, loss_list, window
                else:
                    return False, loss_list, window
            else:
                loss_list.pop(0)
                loss_list.append(loss_stat)
                window.pop(0)
                window.append(loss_stat)
                return False, loss_list, window
    
    def copy_model_and_optimizer(self):
        """Copy the model and optimizer states for resetting after adaptation."""
        model_state = deepcopy(self.model.state_dict())
        optimizer_state = deepcopy(self.optimizer.state_dict())
        return model_state, optimizer_state

    def load_model_and_optimizer(self):
        """Restore the model and optimizer states from copies."""
        self.model.load_state_dict(self.model_states, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
    
    @staticmethod
    def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
        """Entropy of softmax distribution from logits."""
        return -(x.softmax(1) * x.log_softmax(1)).sum(1)

    @staticmethod
    def stat_loss(stat, source_stat):
        l1loss = nn.L1Loss(reduction='mean')
        
        for i in range(len(stat)):
            bs = stat[0][0].shape[0]
            if i == 0:
                losses_aff_mean = l1loss(
                    stat[i][0], 
                    torch.tensor(source_stat['means'][i]).unsqueeze(0).repeat(bs, 1).cuda()
                )
                losses_aff_var = l1loss(
                    stat[i][1], 
                    torch.tensor(source_stat['vars'][i]).unsqueeze(0).repeat(bs, 1).cuda()
                )
            else:
                losses_aff_mean = torch.add(
                    losses_aff_mean, 
                    l1loss(stat[i][0], torch.tensor(source_stat['means'][i]).unsqueeze(0).repeat(bs, 1).cuda())
                )
                losses_aff_var = torch.add(
                    losses_aff_var, 
                    l1loss(stat[i][1], torch.tensor(source_stat['vars'][i]).unsqueeze(0).repeat(bs, 1).cuda())
                )
        
        return losses_aff_mean + losses_aff_var