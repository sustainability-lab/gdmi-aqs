import torch
from einops import rearrange
import xarray as xr
import numpy as np
from box import Box

from typing import List, Dict, Any, Union

def ds_to_xy(ds: xr.Dataset, num_points: int = None, fraction: float = None, mask: np.ndarray = None, vars: List[str] = None):
    if (num_points is None) and (fraction is None):
        raise ValueError("Either num_points or fraction must be provided.")
    if vars is not None:
        ds = ds[vars]

    array = ds.to_array().transpose('lat', 'lon', 'variable').values
    lat_vals, lon_vals = np.meshgrid(ds.lat.values, ds.lon.values, indexing='ij')
    if mask is not None:
        array = array[mask]  # (N, num_vars)
        coords = np.stack([lat_vals[mask], lon_vals[mask]], axis=1)  # (N, 2)
    else:
        array = rearrange(array, 'lat lon variable -> (lat lon) variable')  # (N, num_vars)
        coords = np.stack([lat_vals.ravel(), lon_vals.ravel()], axis=1)  # (N, 2)

    if num_points is not None:
        if num_points > array.shape[0]:
            raise ValueError(f"num_points exceeds the number of available points. Available: {array.shape[0]}, Requested: {num_points}")
    elif fraction is not None:
        if fraction > 1.0 or fraction <= 0.0:
            raise ValueError("fraction must be between 0 and 1.")
        num_points = int(array.shape[0] * fraction)
    indices = np.random.choice(array.shape[0], num_points, replace=False)
    x = coords[indices] # (num_points, 2)
    y = array[indices] # (num_points, num_vars)
    return x, y

def ds_to_task(ds: xr.Dataset, num_context: Union[int, float], num_target: Union[int, float], mask: np.ndarray = None, vars: List[str] = None):
    kwargs = {"ds": ds, "mask": mask, "vars": vars}
    if isinstance(num_context, float):
        kwargs["fraction"] = num_context
    else:
        kwargs["num_points"] = num_context

    xc, yc = ds_to_xy(**kwargs)
    kwargs = {"ds": ds, "mask": mask, "vars": vars}
    if isinstance(num_target, float):
        kwargs["fraction"] = num_target
    else:
        kwargs["num_points"] = num_target
    xt, yt = ds_to_xy(**kwargs)
    batch = Box()
    batch.xc = torch.from_numpy(xc)
    batch.yc = torch.from_numpy(yc)
    batch.xt = torch.from_numpy(xt)
    batch.yt = torch.from_numpy(yt)
    return batch