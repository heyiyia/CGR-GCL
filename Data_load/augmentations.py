import numpy as np
import torch

def DataTransform(sample):
    sample = sample.unsqueeze(0)
    weak_aug = scaling(sample, sigma=2).squeeze(0)
    strong_aug = jitter(permutation(sample, max_segments=6), 0.8).squeeze(0)
    return weak_aug, strong_aug


def jitter(x, sigma=0.8):
    return x + torch.randn_like(x) * sigma


def scaling(x, sigma=1.1):
    factor = np.random.normal(loc=2., scale=sigma, size=(1, x.shape[1], 1))  # (1, 6, 1)
    factor = torch.from_numpy(factor).to(x.device).float()
    return x * factor


def permutation(x, max_segments=5, seg_mode="random"):
    x_np = x.cpu().numpy()[0]
    orig_steps = np.arange(x_np.shape[1])

    num_segs = np.random.randint(1, max_segments + 1)

    if num_segs > 1:
        if seg_mode == "random":
            split_points = np.random.choice(x_np.shape[1] - 1, num_segs - 1, replace=False) + 1
            split_points.sort()
            splits = np.split(orig_steps, split_points)
        else:
            splits = np.array_split(orig_steps, num_segs)

        shuffled_splits = [np.random.permutation(split) for split in splits]
        warp = np.concatenate(shuffled_splits).ravel()
        ret = x_np[:, warp]
    else:
        ret = x_np

    return torch.from_numpy(ret).unsqueeze(0).to(x.device).float()