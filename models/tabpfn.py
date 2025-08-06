import torch
import torch.distributions as dist
from tqdm import tqdm
from tabpfn import TabPFNRegressor

class TABPFN(torch.nn.Module):
    def __init__(self, n_estimators):
        super().__init__()
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(1))
        self.model = TabPFNRegressor(n_estimators=n_estimators)

    def predict(self, xc, yc, xt):
        pred_means = []
        pred_stds = []
        for i in tqdm(range(xc.shape[0])):
            xc_i = xc[i]
            yc_i = yc[i]
            xt_i = xt[i]
            self.model.fit(xc_i.cpu().numpy(), yc_i.cpu().numpy().ravel())
            pred_mean, pred_std = self.model.predict(xt_i.cpu().numpy())
            # print(f"{pred_mean.shape=}, {pred_std.shape=}, {type(pred_mean)=}, {type(pred_std)=}")
            pred_means.append(pred_mean[None, ...])
            pred_stds.append(pred_std[None, ...])
        pred_mean = torch.cat(pred_means, dim=0)
        pred_std = torch.cat(pred_stds, dim=0)
        # print(f"{pred_mean.device} {pred_std.device}")
        return dist.Normal(pred_mean[..., None].cuda(), pred_std[..., None].cuda())