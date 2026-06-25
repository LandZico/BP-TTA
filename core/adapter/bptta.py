import torch
import torch.nn as nn
from ..utils.custom_transforms import get_tta_transforms
from ..utils import memory
from .base_adapter import BaseAdapter, softmax_entropy
from ..utils.bn_layers import BatchBN1d, BatchBN2d
from ..utils.utils import set_named_submodule, get_named_submodule
from collections import defaultdict
from core.model.split_model import split_up_model
import random

class BPTTA(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        super(BPTTA, self).__init__(cfg, model, optimizer)
        self.model = model
        self.model_ema = self.build_ema(self.model)
        self.batch_size = cfg.TEST.BATCH_SIZE
        self.conf_thresh = cfg.ADAPTER.BPTTA.CONF_THRESH
        self.batch_size_per_class = cfg.ADAPTER.BPTTA.BATCH_SIZE_PER_CLASS
        self.num_classes = cfg.CORRUPTION.NUM_CLASS
        self.nu = cfg.ADAPTER.BPTTA.NU
        self.mem = memory.MB(capacity=self.cfg.ADAPTER.BPTTA.MEMORY_SIZE, num_class=cfg.CORRUPTION.NUM_CLASS, per_class=cfg.ADAPTER.BPTTA.MEMORY_PER_CLASS)
        self.transform = get_tta_transforms(cfg)
        self.lamda = cfg.ADAPTER.BPTTA.LAMBDA
        self.feature_extractor, self.classifier = split_up_model(
            self.model,
            cfg.MODEL.ARCH,
            cfg.CORRUPTION.DATASET
        )
        self.clip = cfg.ADAPTER.CLIP_GRAD_NORM
        device = next(self.model.parameters()).device
        self.prototypes = torch.zeros(self.num_classes, self.classifier.in_features).to(device)
        self.proto_momentum = cfg.ADAPTER.BPTTA.LAMBDA_PROTO 
        self.initialize_prototypes_from_fc(self.model)

    def initialize_prototypes_from_fc(self, model):
        last_linear = None
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                last_linear = module
                last_linear_name = name

        if last_linear is None:
            raise RuntimeError("No Linear layer found in model for prototype initialization.")
        
        fc_weight = last_linear.weight.data 

        self.prototypes.data.copy_(fc_weight)

    @staticmethod
    def update_ema_variables(ema_model, model, nu):
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data[:] = (1 - nu) * ema_param[:].data[:] + nu * param[:].data[:]
        return ema_model

    def classify_with_prototypes(self, feats, temperature):
        feats_norm = feats / (feats.norm(dim=1, keepdim=True) + 1e-6)
        proto_norm = self.prototypes / (self.prototypes.norm(dim=1, keepdim=True) + 1e-6)

        sim = torch.mm(feats_norm, proto_norm.t()) 
        return sim
    
    def proto_loss_cosine(self, feats, teacher_pseudo_labels, teacher_confidences, conf_thresh=0.0):
        device = feats.device
        mask = (teacher_confidences >= conf_thresh).to(device)
        
        if mask.sum() == 0:
            return None, mask
        
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        selected_feats = feats[idx]  
        selected_labels = teacher_pseudo_labels[idx].to(device) 
        selected_prototypes = self.prototypes[selected_labels] 
        
        feats_norm = selected_feats / (selected_feats.norm(dim=1, keepdim=True) + 1e-6) 
        target_prototypes = selected_prototypes / (selected_prototypes.norm(dim=1, keepdim=True) + 1e-6)
        cosine_sim = torch.sum(feats_norm * target_prototypes, dim=1) 

        loss = (1 - cosine_sim).mean()

        return loss, mask

    def update_prototypes(self, feats, pseudo_labels, sim, confs=None, conf_thresh=0.8):
        with torch.no_grad():
            for i in range(feats.size(0)):
                label = int(pseudo_labels[i].item())
                confidence = float(sim[i].max().item()) if confs is None else float(confs[i])
                if confidence > conf_thresh:
                    new_feat = feats[i]
                    self.prototypes[label] = (
                        self.proto_momentum * self.prototypes[label] + (1.0 - self.proto_momentum) * new_feat
                    )

    def forward(self, x):
        with torch.no_grad():
            self.model_ema.eval()
            ema_out = self.model_ema(x)
            predict = torch.softmax(ema_out, dim=1) 
            pseudo_label = torch.argmax(predict, dim=1) 
            entropy = torch.sum(- predict * torch.log(predict + 1e-6), dim=1) 
            confidence = predict.max(dim=1)[0] 

        for i, data in enumerate(x):
            p_l = pseudo_label[i].item()
            uncertainty = entropy[i].item()
            conf = confidence[i].item()

            current_instance = (data, p_l, uncertainty, conf)
            self.mem.add_instance(current_instance)

        self.update_model(self.model, self.optimizer, x, pseudo_label, confidence)

        return ema_out
    
    def update_model(self, model, optimizer, curr_x, curr_pseudo, curr_conf):
        model.train()
        self.model_ema.train()

        sup_data = self.build_balanced_batch(curr_x, curr_pseudo, curr_conf)[0]

        l_sup = None
        l_proto = None

        device = next(model.parameters()).device

        if len(sup_data) > 0:
            with torch.no_grad():
                ema_sup_out = self.model_ema(sup_data)
                ema_prob = torch.softmax(ema_sup_out, dim=1) 
                teacher_pseudo = torch.argmax(ema_prob, dim=1)  
                teacher_conf = torch.max(ema_prob, dim=1)[0]  

            strong_sup_aug = self.transform(sup_data).to(device)
            stu_sup_out = model(strong_sup_aug)
 
            l_sup = softmax_entropy(stu_sup_out, ema_sup_out).mean()

            feats = self.feature_extractor(sup_data)
            sim_no_grad = self.classify_with_prototypes(feats, temperature=getattr(self.cfg.ADAPTER, "PROTO_TEMP", 1.0)) 
            self.update_prototypes(feats, teacher_pseudo, sim_no_grad, confs=teacher_conf, conf_thresh=getattr(self.cfg.ADAPTER, "PROTO_CONF_THRESH", 0.8))

            l_proto = self.proto_loss_cosine(feats, teacher_pseudo, teacher_conf, conf_thresh=self.conf_thresh)[0]

        if l_proto == None:
            loss = l_sup
        else:
            loss = l_sup + self.lamda * l_proto
        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip)
        optimizer.step()

        self.update_ema_variables(self.model_ema, model, self.nu)

    def build_balanced_batch(self, curr_x, curr_pseudo, curr_conf):
        device = curr_x.device
        per_class_target = self.batch_size_per_class

        curr_by_class = defaultdict(list)
        for i in range(curr_x.size(0)):
            lbl = curr_pseudo[i].item()
            conf = curr_conf[i].item()
            curr_by_class[lbl].append((curr_x[i].to(device), conf))

        mem_data, mem_labels, _, mem_conf = self.mem.get_memory()
        mem_by_class = defaultdict(list)
        for data, lbl, conf in zip(mem_data, mem_labels, mem_conf):
            mem_by_class[lbl].append((data.to(device), conf))

        selected_imgs = []
        selected_labels = []
        if self.num_classes < 100:
            for c in range(self.num_classes):
                candidates = []

                # majority class
                if c in curr_by_class:
                    curr_samples = curr_by_class[c]
                    if len(curr_samples) > per_class_target:
                        curr_sorted = sorted(curr_samples, key=lambda x: x[1], reverse=True)
                        candidates.extend(curr_sorted[:per_class_target])
                    else:
                        candidates.extend(curr_samples)

                # minority class
                if c in curr_by_class and len(curr_by_class[c]) <= per_class_target:
                    if c in mem_by_class:
                        mem_sorted = sorted(mem_by_class[c], key=lambda x: x[1], reverse=True)
                        need_count = per_class_target - len(candidates)
                        if need_count > 0:
                            candidates.extend(mem_sorted[:need_count])

                # if still not enough, pad with highest confidence samples
                if len(candidates) < per_class_target and candidates:
                    while len(candidates) < per_class_target:
                        candidates.append(max(candidates, key=lambda x: x[1]))

                # if class not in current but in memory, sample from memory
                if c not in curr_by_class and c in mem_by_class:
                    mem_cands = mem_by_class[c][:]
                    random.shuffle(mem_cands)
                    candidates.extend(mem_cands[:per_class_target])

                for img, _ in candidates:
                    selected_imgs.append(img.to(device))
                    selected_labels.append(c)
        # for very large num_classes
        else:
            all_selected = []

            num_classes = len(curr_by_class)
            total_target = per_class_target * num_classes

            if total_target > self.batch_size:
                per_class_target_adj = self.batch_size // num_classes
            else:
                per_class_target_adj = per_class_target

            for c, curr_samples in curr_by_class.items():
                candidates = []

                curr_sorted = sorted(curr_samples, key=lambda x: x[1], reverse=True)
                candidates.extend(curr_sorted[:per_class_target_adj])

                if len(candidates) < per_class_target_adj and c in mem_by_class:
                    mem_sorted = sorted(mem_by_class[c], key=lambda x: x[1], reverse=True)
                    need = per_class_target_adj - len(candidates)
                    candidates.extend(mem_sorted[:need])

                if len(candidates) < per_class_target_adj and candidates:
                    while len(candidates) < per_class_target_adj:
                        candidates.append(max(candidates, key=lambda x: x[1]))

                for img, _ in candidates:
                    all_selected.append((img.to(device), c))

            while len(all_selected) < self.batch_size:
                if len(mem_by_class) == 0:
                    break
                rc = random.choice(list(mem_by_class.keys()))
                mem_cands = mem_by_class[rc]
                if mem_cands:
                    random.shuffle(mem_cands)
                    for img, _ in mem_cands[:per_class_target_adj]:
                        all_selected.append((img.to(device), rc))
                        if len(all_selected) >= self.batch_size:
                            break

            selected_imgs = [x[0] for x in all_selected]
            selected_labels = [x[1] for x in all_selected]

        if not selected_imgs:
            return None, None

        balanced_x = torch.stack(selected_imgs).to(device)
        balanced_y = torch.tensor(selected_labels, dtype=torch.long).to(device)

        return balanced_x, balanced_y

    def configure_model(self, model: nn.Module):
        model.requires_grad_(False)
        normlayer_names = []

        for name, sub_module in model.named_modules():
            if isinstance(sub_module, nn.BatchNorm1d) or isinstance(sub_module, nn.BatchNorm2d):
                normlayer_names.append(name)

        for name in normlayer_names:
            bn_layer = get_named_submodule(model, name)
            if isinstance(bn_layer, nn.BatchNorm1d):
                NewBN = BatchBN1d
            elif isinstance(bn_layer, nn.BatchNorm2d):
                NewBN = BatchBN2d
            else:
                raise RuntimeError()

            batch_bn = NewBN(bn_layer, self.cfg.ADAPTER.BPTTA.ALPHA)
            batch_bn.requires_grad_(True)
            set_named_submodule(model, name, batch_bn)
        return model
