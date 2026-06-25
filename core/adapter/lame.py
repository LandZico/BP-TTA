import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from .base_adapter import BaseAdapter

logger = logging.getLogger(__name__)


class AffinityMatrix:
    """Base class for affinity matrix computation."""
    
    def __init__(self, **kwargs):
        pass
    
    def __call__(self, X, **kwargs):
        raise NotImplementedError
    
    def is_psd(self, mat):
        """Check if matrix is positive semi-definite."""
        eigenvalues = torch.linalg.eigvals(mat).real.sort(descending=True)[0]
        return eigenvalues, float((mat == mat.t()).all() and (eigenvalues >= 0).all())
    
    def symmetrize(self, mat):
        """Symmetrize matrix."""
        return 0.5 * (mat + mat.t())


class kNN_affinity(AffinityMatrix):
    """k-Nearest Neighbors affinity matrix."""
    
    def __init__(self, knn: int, **kwargs):
        super().__init__(**kwargs)
        self.knn = knn
    
    def __call__(self, X):
        N = X.size(0)
        dist = torch.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1, p=2)  # [N, N]
        n_neighbors = min(self.knn + 1, N)
        
        knn_index = dist.topk(n_neighbors, -1, largest=False).indices[:, 1:]  # [N, knn]
        
        W = torch.zeros(N, N, device=X.device)
        W.scatter_(dim=-1, index=knn_index, value=1.0)
        
        return W


class rbf_affinity(AffinityMatrix):
    """RBF (Gaussian) affinity matrix."""
    
    def __init__(self, sigma: float, **kwargs):
        super().__init__(**kwargs)
        self.sigma = sigma
        self.k = kwargs.get('knn', 5)
    
    def __call__(self, X):
        N = X.size(0)
        dist = torch.norm(X.unsqueeze(0) - X.unsqueeze(1), dim=-1, p=2)  # [N, N]
        n_neighbors = min(self.k, N)
        
        kth_dist = dist.topk(k=n_neighbors, dim=-1, largest=False).values[:, -1]
        sigma = kth_dist.mean() if self.sigma == 'auto' else self.sigma
        
        rbf = torch.exp(- dist ** 2 / (2 * sigma ** 2))
        return rbf


class linear_affinity(AffinityMatrix):
    """Linear (dot product) affinity matrix."""
    
    def __call__(self, X: torch.Tensor):
        return torch.matmul(X, X.t())


def laplacian_optimization(unary, kernel, bound_lambda=1, max_steps=100):
    """
    Laplacian regularized optimization.
    """
    E_list = []
    oldE = float('inf')
    Y = (-unary).softmax(-1)  # [N, K]
    
    for i in range(max_steps):
        pairwise = bound_lambda * kernel.matmul(Y)  # [N, K]
        exponent = -unary + pairwise
        Y = exponent.softmax(-1)
        E = entropy_energy(Y, unary, pairwise, bound_lambda).item()
        E_list.append(E)
        
        if i > 1 and abs(E - oldE) <= 1e-8 * abs(oldE):
            logger.debug(f'Laplacian optimization converged in {i} iterations')
            break
        else:
            oldE = E
    
    return Y


def entropy_energy(Y, unary, pairwise, bound_lambda):
    """Compute entropy energy."""
    E = (unary * Y - bound_lambda * pairwise * Y + Y * torch.log(Y.clamp(1e-20))).sum()
    return E


class LAME(BaseAdapter):
    """
    LAME: Parameter-free Online Test-time Adaptation
    Paper: https://arxiv.org/abs/2201.05718
    """
    
    def __init__(self, cfg, model, optimizer):
        super(LAME, self).__init__(cfg, model, optimizer)
        
        # LAME hyperparameters
        affinity_type = cfg.ADAPTER.LAME.AFFINITY
        self.sigma = cfg.ADAPTER.LAME.SIGMA
        self.knn = cfg.ADAPTER.LAME.KNN
        self.force_symmetry = cfg.ADAPTER.LAME.FORCE_SYMMETRY

        
        # Create affinity function
        if affinity_type == 'knn':
            self.affinity = kNN_affinity(knn=self.knn)
        elif affinity_type == 'rbf':
            self.affinity = rbf_affinity(sigma=self.sigma, knn=self.knn)
        elif affinity_type == 'linear':
            self.affinity = linear_affinity()
        else:
            raise ValueError(f"Unknown affinity type: {affinity_type}")
        
        # Split model into feature extractor and classifier
        from core.model.split_model import split_up_model
        self.feature_extractor, self.classifier = split_up_model(
            self.model, 
            cfg.MODEL.ARCH, 
            cfg.CORRUPTION.DATASET
        )
        
        # Save initial state
        self.model_state, _ = self.copy_model_and_optimizer()
        
        logger.info(f"LAME initialized with {affinity_type} affinity, "
                   f"knn={self.knn}, sigma={self.sigma}, force_symmetry={self.force_symmetry}")
    
    def configure_model(self, model: nn.Module):
        """Configure model for LAME (no updates needed)."""
        model.eval()
        model.requires_grad_(False)
        return model
    
    @torch.no_grad()
    def forward_and_adapt(self, batch_data, model, optimizer):
        """
        Forward and adapt using LAME (parameter-free, no actual adaptation).
        """
        # Extract features
        features = self.feature_extractor(batch_data)
        outputs = self.classifier(features)
        
        # Compute unary potentials
        unary = -torch.log(outputs.softmax(dim=1) + 1e-10)  # [N, K]
        
        # Normalize features and compute affinity matrix
        features = F.normalize(features, p=2, dim=-1)  # [N, d]
        kernel = self.affinity(features)  # [N, N]
        
        # Force symmetry if needed
        if self.force_symmetry:
            kernel = 0.5 * (kernel + kernel.t())
        
        # Perform Laplacian optimization
        outputs = laplacian_optimization(unary, kernel)
        
        return outputs
    
    def copy_model_and_optimizer(self):
        """Copy model state (no optimizer needed for LAME)."""
        model_state = deepcopy(self.model.state_dict())
        return model_state, None
    
    def reset(self):
        """Reset model to initial state."""
        if self.model_state is None:
            raise Exception("Cannot reset without saved model state")
        self.model.load_state_dict(self.model_state, strict=True)
        logger.info("Model reset to initial state")