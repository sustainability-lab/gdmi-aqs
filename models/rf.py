from sklearn.ensemble import RandomForestRegressor
import numpy as np
import torch
from tqdm import tqdm


class RF(torch.nn.Module):
    def __init__(self, n_estimators):
        super().__init__()
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(1))
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=42,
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
            preds = np.array([estimator.predict(xt_i.cpu().numpy()) for estimator in self.model.estimators_])
            pred_mean, pred_std = torch.tensor(preds).mean(dim=0), torch.tensor(preds).std(dim=0)
            pred_means.append(pred_mean[None, ...])
            pred_stds.append(pred_std[None, ...])
        pred_mean = torch.cat(pred_means, dim=0)
        pred_std = torch.cat(pred_stds, dim=0)
        return torch.distributions.Normal(pred_mean[..., None].cuda(), pred_std[..., None].cuda())