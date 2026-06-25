# core/adapter/source.py
import torch
import torch.nn as nn
from .base_adapter import BaseAdapter  # 继承基类


class Source(BaseAdapter):
    def __init__(self, cfg, model, optimizer):
        """
        无测试时适应的适配器：直接使用预训练模型推理，不更新任何参数
        """
        super().__init__(cfg, model, optimizer)  # 调用基类初始化
        # 无需额外初始化，因为不做适应

    def configure_model(self, model):
        """
        配置模型为评估模式：冻结所有参数，BN 层使用训练时的统计量
        """
        # 1. 冻结所有参数（确保不更新）
        for param in model.parameters():
            param.requires_grad = False
        
        # 2. 模型切换到评估模式（关键：BN 层使用 running stats）
        model.eval()
        
        return model

    def forward(self, x):
        """仅做前向传播，不更新参数（无适应逻辑）"""
        # 禁用梯度计算（提高速度，节省内存）
        with torch.no_grad():
            output = self.model(x)  # 直接调用模型推理
        return output

    def __call__(self, x):
        """框架接口：返回前向传播结果"""
        return self.forward(x)