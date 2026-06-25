import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


def split_up_model(model, arch, dataset_name):
    """
    Split model into feature extractor and classifier.
    
    Args:
        model: The full model
        arch: Model architecture name
        dataset_name: Dataset name
    
    Returns:
        feature_extractor, classifier
    """
    arch = arch.lower()
    dataset_name = dataset_name.lower()

    if isinstance(model, nn.Sequential):
        if 'model' in model._modules:
            model = model._modules['model']

    if ('resnet' in arch or 'r50' in arch or 'r101' in arch) and 'wide' not in arch:
        # Standard ResNet architecture
        if hasattr(model, 'fc'):
            # Extract all layers except the final fc layer
            modules = list(model.children())[:-1]
            feature_extractor = nn.Sequential(*modules)
            
            # Add adaptive pooling and flatten if not present
            if not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)) for m in modules):
                feature_extractor.add_module('avgpool', nn.AdaptiveAvgPool2d((1, 1)))
            feature_extractor.add_module('flatten', nn.Flatten(1))
            
            classifier = model.fc
        elif hasattr(model, 'linear'):
            modules = list(model.children())[:-1]
            feature_extractor = nn.Sequential(*modules)
            
            if not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)) for m in modules):
                feature_extractor.add_module('avgpool', nn.AdaptiveAvgPool2d((1, 1)))
            feature_extractor.add_module('flatten', nn.Flatten(1))
            
            classifier = model.linear
        else:
            raise ValueError(f"Unknown ResNet structure for {arch}")
    
    elif 'wide_resnet' in arch or 'wideresnet' in arch:
        # Wide ResNet
        if hasattr(model, 'fc'):
            modules = list(model.children())[:-1]
            feature_extractor = nn.Sequential(*modules)
            
            # Check if we need pooling
            if not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)) for m in modules):
                feature_extractor.add_module('avgpool', nn.AdaptiveAvgPool2d((1, 1)))
            feature_extractor.add_module('flatten', nn.Flatten(1))
            
            classifier = model.fc
        elif hasattr(model, 'linear'):
            modules = list(model.children())[:-1]
            feature_extractor = nn.Sequential(*modules)
            
            if not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)) for m in modules):
                feature_extractor.add_module('avgpool', nn.AdaptiveAvgPool2d((1, 1)))
            feature_extractor.add_module('flatten', nn.Flatten(1))
            
            classifier = model.linear
        else:
            raise ValueError(f"Unknown Wide ResNet structure")
    
    elif 'efficientnet' in arch:
        # EfficientNet
        feature_extractor = nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1)
        )
        classifier = model.classifier
    
    elif 'vit' in arch or 'vision_transformer' in arch:
        # Vision Transformer
        class ViTFeatureExtractor(nn.Module):
            def __init__(self, vit_model):
                super().__init__()
                self.vit = vit_model
            
            def forward(self, x):
                x = self.vit.conv_proj(x)
                x = x.flatten(2).transpose(1, 2)
                x = self.vit.encoder(x)
                x = x[:, 0]  # Take CLS token
                return x
        
        feature_extractor = ViTFeatureExtractor(model)
        classifier = model.heads.head if hasattr(model, 'heads') else model.head
    
    elif 'swin' in arch:
        # Swin Transformer
        class SwinFeatureExtractor(nn.Module):
            def __init__(self, swin_model):
                super().__init__()
                self.features = swin_model.features
                self.norm = swin_model.norm
                self.permute = swin_model.permute
                self.avgpool = swin_model.avgpool
                self.flatten = swin_model.flatten
            
            def forward(self, x):
                x = self.features(x)
                x = self.norm(x)
                x = self.permute(x)
                x = self.avgpool(x)
                x = self.flatten(x)
                return x
        
        feature_extractor = SwinFeatureExtractor(model)
        classifier = model.head
    
    else:
        # Default fallback: try to intelligently split
        logger.warning(f"Using default model splitting for {arch}")
        # Try to find the classifier layer
        if hasattr(model, 'fc'):
            classifier_name = 'fc'
        elif hasattr(model, 'linear'):
            classifier_name = 'linear'
        elif hasattr(model, 'classifier'):
            classifier_name = 'classifier'
        elif hasattr(model, 'head'):
            classifier_name = 'head'
        else:
            raise ValueError(f"Cannot find classifier layer for {arch}")
        
        # Build feature extractor
        modules = []
        found_classifier = False
        for name, module in model.named_children():
            if name == classifier_name:
                found_classifier = True
                classifier = module
                break
            modules.append(module)
        
        if not found_classifier:
            raise ValueError(f"Could not split model {arch}")
        
        feature_extractor = nn.Sequential(*modules)
        
        # Ensure proper pooling and flattening
        if not any(isinstance(m, (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d, nn.Flatten)) 
                   for m in feature_extractor.modules()):
            feature_extractor.add_module('avgpool', nn.AdaptiveAvgPool2d((1, 1)))
        
        if not any(isinstance(m, nn.Flatten) for m in feature_extractor.modules()):
            feature_extractor.add_module('flatten', nn.Flatten(1))
    
    # Verify the split works
    with torch.no_grad():
        if 'cifar' in dataset_name:
            test_input = torch.randn(2, 3, 32, 32).cuda()
        elif 'imagenet' in dataset_name:
            test_input = torch.randn(2, 3, 224, 224).cuda()
        else:
            test_input = torch.randn(2, 3, 224, 224).cuda()
        
        try:
            features = feature_extractor(test_input)
            outputs = classifier(features)
            logger.info(f"Model split successful: feature dim={features.shape[1]}, "
                       f"output dim={outputs.shape[1]}")
        except Exception as e:
            logger.error(f"Model split verification failed: {e}")
            raise ValueError(f"Failed to split model correctly: {e}")
    
    return feature_extractor, classifier