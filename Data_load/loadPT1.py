import torch
import os
from torch.utils.data import Dataset, DataLoader
from scipy.signal import welch
from torchvision.transforms import Resize, ToTensor, Normalize, Compose
import numpy as np
from PIL import Image
from Data_load.augmentations import DataTransform



IMG_SIZE = 224

transform = Compose([
    Resize((IMG_SIZE, IMG_SIZE)),
    ToTensor(),
    Normalize(mean=[0.5], std=[0.5])
])


class MyDataset(Dataset):
    def __init__(self, samples, labels, fs=100):
        self.samples = samples
        self.labels = labels.long()
        self.fs = fs

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        x = self.samples[index]
        y = self.labels[index]

        if x.ndim == 1:
            f, pxx = welch(x.numpy(), fs=self.fs, nperseg=256)
            spec = pxx
        else:
            spec_list = []
            for ch in range(x.shape[0]):
                f, pxx = welch(x[ch].numpy(), fs=self.fs, nperseg=256)
                spec_list.append(pxx)
            spec = np.mean(np.stack(spec_list), axis=0)

        spec_min, spec_max = spec.min(), spec.max()
        spec_norm = (spec - spec_min) / (spec_max - spec_min + 1e-8)
        spec_img = (spec_norm * 255).astype(np.uint8)

        spec_pil = Image.fromarray(spec_img).convert("L")

        spec_tensor = transform(spec_pil)
        spec_rgb = spec_tensor.repeat(3, 1, 1)

        x_aug1, x_aug2 = DataTransform(x)

        return x, spec_rgb, x_aug1, x_aug2, y


def Load_Dataset(file_path, fs=100):
    assert os.path.exists(file_path), f"File not found: {file_path}"
    dataset = torch.load(file_path)
    X = dataset["samples"]
    y = dataset["labels"]

    return MyDataset(X, y, fs=fs)


def data_generator(data_path, batch_size, training_mode, fs=100):
    if "ft_1p" in training_mode:
        print("Loading train_1perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_1perc.pt"), fs)
    elif "ft_2p" in training_mode:
        print("Loading train_2perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_2perc.pt"), fs)
    elif "ft_3p" in training_mode:
        print("Loading train_3perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_3perc.pt"), fs)
    elif "ft_5p" in training_mode:
        print("Loading train_5perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_5perc.pt"), fs)
    elif "ft_10p" in training_mode:
        print("Loading train_10perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_10perc.pt"), fs)
    elif "ft_20p" in training_mode:
        print("Loading train_20perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_20perc.pt"), fs)
    elif "ft_50p" in training_mode:
        print("Loading train_50perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_50perc.pt"), fs)
    elif "ft_75p" in training_mode:
        print("Loading train_75perc data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train_75perc.pt"), fs)
    else:
        print("Loading all_train_data...")
        train_dataset = Load_Dataset(os.path.join(data_path, "train.pt"), fs)

    valid_dataset = Load_Dataset(os.path.join(data_path, "val.pt"), fs)
    test_dataset = Load_Dataset(os.path.join(data_path, "test.pt"), fs)

    if len(train_dataset) < batch_size:
        batch_size = 16

    num_workers = 8

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    return train_loader, valid_loader, test_loader