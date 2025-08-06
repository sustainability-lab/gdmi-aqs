import math
import numpy as np
import torch
import torch.distributions as dist
from box import Box as AttrDict

# def kernel(x1, x2, log_lengthscale, log_scale):
#     """
#     x1: Tensor of shape (n1, d)
#     x2: Tensor of shape (n2, d)
#     log_lengthscale: Tensor of shape (d,)
#     """
#     x1_ = x1 / torch.exp(log_lengthscale).reshape(1, -1)
#     x2_ = x2 / torch.exp(log_lengthscale).reshape(1, -1)
#     diff = x1_.unsqueeze(1) - x2_.unsqueeze(0)  # Shape (n1, n2, d)
#     sq_dist = torch.sum(diff ** 2, dim=-1)  # Shape (n1, n2)
#     return log_scale.exp() * torch.exp(-0.5 * sq_dist)  # Shape (n1, n2)

# Matern32
def kernel(x1, x2, log_lengthscale, log_scale):
    """
    Numerically stable Matérn 3/2 kernel.

    x1: Tensor of shape (n1, d)
    x2: Tensor of shape (n2, d)
    log_lengthscale: Tensor of shape (d,)
    log_scale: Tensor of shape (1,) or a scalar
    """
    # Use a small constant for numerical stability
    EPSILON = 1e-10
    
    # Apply lengthscales
    x1_ = x1 / torch.exp(log_lengthscale).reshape(1, -1)
    x2_ = x2 / torch.exp(log_lengthscale).reshape(1, -1)
    
    # Compute squared Euclidean distance
    diff = x1_.unsqueeze(1) - x2_.unsqueeze(0)  # Shape (n1, n2, d)
    sq_dist = torch.sum(diff ** 2, dim=-1)      # Shape (n1, n2)

    # --- MAIN FIX ---
    # Add epsilon before sqrt for stability
    dist = torch.sqrt(sq_dist + EPSILON)
    # --- END FIX ---
    
    # Matérn 3/2 formula
    # Using float constant for sqrt(3) is fine and standard
    sqrt3_dist = np.sqrt(3) * dist
    
    # Calculate kernel
    K = torch.exp(log_scale) * (1 + sqrt3_dist) * torch.exp(-sqrt3_dist)
    
    return K # Shape (n1, n2)


class GP(torch.nn.Module):
    def __init__(self, dim_x=2, dim_y=1):
        super(GP, self).__init__()
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.log_lengthscale = torch.nn.Parameter(torch.tensor([math.log(0.01), math.log(0.01)]))
        self.log_scale = torch.nn.Parameter(torch.tensor(math.log(5.0)))
        self.log_noise = torch.nn.Parameter(torch.tensor(math.log(0.001)))
        self.mean = torch.nn.Parameter(torch.tensor(0.0))  # Mean function, can be extended later

    def forward(self, batch):
        x_, y_ = batch.x, batch.y  # x: (n, d), y: (n, 1)
        running_loss = 0.0
        for i in range(batch.x.shape[0]):
            x, y = x_[i], y_[i]  # x_: (n, d), y_: (n, 1)
            K = kernel(x, x, self.log_lengthscale, self.log_scale)  # Shape (n, n)
            # K.diagonal().add_(torch.exp(self.log_noise))
            K = K + torch.eye(K.shape[0], device=K.device) * torch.exp(self.log_noise) + 1e-10
            L = torch.linalg.cholesky(K) # Cholesky decomposition
            alpha = torch.linalg.solve(L.T, torch.linalg.solve(L, y - self.mean)) # Shape (n, 1)
            # print(f"alpha shape: {alpha.shape}, y shape: {y.shape}")
            loss = 0.5 * (y.T - self.mean) @ alpha + torch.sum(torch.log(torch.diagonal(L))) + 0.5 * len(y) * np.log(2 * np.pi)
            running_loss += (loss / len(y))
        loss = running_loss / batch.x.shape[0]  # Average loss over all contexts
        outs = AttrDict()
        outs.loss = loss.squeeze()  # Remove singleton dimension

        with torch.no_grad():
            print("#" * 20)
            print(f"{self.log_lengthscale.exp()=}")
            print(f"{self.log_scale.exp()=}")
            print(f"{self.log_noise.exp()=}")
            print(f"{self.mean=}")
            print(f"{outs.loss=}")
            print("#" * 20)

        return outs
        
    def predict(self, xc, yc, xt):
        """
        xc: Context inputs (n_ctx, d)
        yc: Context outputs (n_ctx, 1)
        xt: Target inputs (n_tar, d)
        """
        def _predict(xc, yc, xt):
            K_ctx = kernel(xc, xc, self.log_lengthscale, self.log_scale)
            K_ctx.diagonal().add_(torch.exp(self.log_noise))
            K_tar_ctx = kernel(xt, xc, self.log_lengthscale, self.log_scale)
            K_tar_tar = kernel(xt, xt, self.log_lengthscale, self.log_scale)
            K_tar_tar.diagonal().add_(torch.exp(self.log_noise) + 1e-10)
            L = torch.linalg.cholesky(K_ctx)
            alpha = torch.linalg.solve(L.T, torch.linalg.solve(L, yc - self.mean))
            mean = K_tar_ctx @ alpha + self.mean
            v = torch.linalg.solve(L, K_tar_ctx.T)
            var = K_tar_tar - v.T @ v
            return mean, var.diagonal().reshape(mean.shape)
        mean, var = torch.vmap(_predict)(xc, yc, xt)
        # print(f"GP predict: {mean.shape=}, {var.shape=}")
        return dist.Normal(mean, var.sqrt())