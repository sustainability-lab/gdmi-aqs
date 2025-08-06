from sklearn.neighbors import KNeighborsRegressor
import numpy as np
import torch
from tqdm import tqdm


class IDW(torch.nn.Module):
    def __init__(self, n_neighbors):
        super().__init__()
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(1))
        self.model = KNeighborsRegressor(
            n_neighbors=n_neighbors,
            weights='distance',            
            # max_depth=10,
            # min_samples_split=5,
            # min_samples_leaf=2
        )

    def predict(self, xc, yc, xt):
        pred_means = []
        pred_stds = []
        for i in tqdm(range(xc.shape[0])):
            xc_i = xc[i]
            yc_i = yc[i]
            xt_i = xt[i]
            self.model.fit(xc_i.cpu().numpy(), yc_i.cpu().numpy().ravel())
            pred_mean = torch.tensor(self.model.predict(xt_i.cpu().numpy()))
            pred_std = torch.zeros_like(pred_mean) + 1e-6
            pred_means.append(pred_mean[None, ...])
            pred_stds.append(pred_std[None, ...])
        pred_mean = torch.cat(pred_means, dim=0)
        pred_std = torch.cat(pred_stds, dim=0)
        return torch.distributions.Normal(pred_mean[..., None].cuda(), pred_std[..., None].cuda())