import os
import numpy as np
import torch
from torch.utils.data import Dataset
from itertools import permutations


class CustomDataset(Dataset):
    """PyTorch Dataset for loading pre-processed voxel features"""

    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir: Directory containing .npy files (features) and labels
            transform: Optional transform to be applied on a sample
        """
        self.data_dir = data_dir
        self.transform = transform

        # Load all .npy files from directory
        self.samples = []
        self.labels = []

        for filename in os.listdir(data_dir):
            if filename.endswith('.npy'):
                filepath = os.path.join(data_dir, filename)
                data = np.load(filepath, allow_pickle=True).item()

                # Assuming each .npy contains {'features': ..., 'label': ...}
                if isinstance(data, dict):
                    self.samples.append(data['features'])
                    self.labels.append(data['label'])
                else:
                    # If it's just the features array, need separate label file
                    self.samples.append(data)

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.float32)

        # Convert from (N, H, W, D, C) to (N, C, H, W, D) for PyTorch
        # Original shape: (batch, 24, 24, 24, 16)
        # PyTorch expects: (batch, 16, 24, 24, 24)
        if len(self.samples.shape) == 5:
            self.samples = np.transpose(self.samples, (0, 4, 1, 2, 3))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = torch.from_numpy(self.samples[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.float32).unsqueeze(0)

        if self.transform:
            sample = self.transform(sample)

        return sample, label


class H5Dataset(Dataset):
    """Load directly from data.h5 file (without augmentation)"""

    def __init__(self, h5_path, split='train'):
        """
        Args:
            h5_path: Path to data.h5 file
            split: 'train', 'valid', or 'test'
        """
        import h5py

        with h5py.File(h5_path, 'r') as f:
            self.samples = f[f'{split}_x'][:]
            self.labels = f[f'{split}_y'][:]

        # Convert from (N, H, W, D, C) to (N, C, H, W, D)
        self.samples = np.transpose(self.samples, (0, 4, 1, 2, 3))
        self.samples = self.samples.astype(np.float32)
        self.labels = self.labels.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = torch.from_numpy(self.samples[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.float32).unsqueeze(0)
        return sample, label


class AugmentedH5Dataset(Dataset):
    """
    Load from data.h5 file with 24-rotation augmentation

    This implements the same data augmentation as the TensorFlow version:
    - 6 rotation planes (permutations of 3 axes)
    - 4 rotation angles per plane (0°, 90°, 180°, 270°)
    - Total: 24 rotations per sample
    """

    def __init__(self, h5_path, split='train', augment=True):
        """
        Args:
            h5_path: Path to data.h5 file
            split: 'train', 'valid', or 'test'
            augment: If True, apply 24-rotation augmentation
        """
        import h5py

        with h5py.File(h5_path, 'r') as f:
            self.samples = f[f'{split}_x'][:]
            self.labels = f[f'{split}_y'][:]

        # Convert from (N, H, W, D, C) to (N, C, H, W, D)
        self.samples = np.transpose(self.samples, (0, 4, 1, 2, 3))
        self.samples = self.samples.astype(np.float32)
        self.labels = self.labels.astype(np.float32)

        self.augment = augment

        if self.augment:
            # 生成24种旋转变换
            # 张量形状是 (C, H, W, D) = (16, 24, 24, 24)
            # 维度索引: 0=C, 1=H, 2=W, 3=D
            # 我们在空间维度(H, W, D)上旋转，对应索引1, 2, 3
            self.rotation_planes = list(permutations([1, 2, 3], 2))  # (H, W, D) -> dims 1,2,3
            # print(f"数据增强已启用: 每个样本将生成24种旋转变换")
            print(f"原始数据: {len(self.samples)} 样本")
            print(f"增强后: {len(self.samples) * 24} 样本")

    def __len__(self):
        if self.augment:
            return len(self.samples) * 24
        return len(self.samples)

    def _rotate_sample(self, sample, rotation_idx):
        """
        对样本应用指定的旋转变换

        Args:
            sample: 形状为 (C, H, W, D) 的张量
            rotation_idx: 0-23之间的旋转索引

        Returns:
            旋转后的样本
        """
        # 确定使用哪个平面和旋转几次
        plane_idx = rotation_idx // 4
        k = rotation_idx % 4  # 旋转次数 (0, 1, 2, 3 对应 0°, 90°, 180°, 270°)

        plane = self.rotation_planes[plane_idx]

        # 使用torch.rot90进行旋转
        if k == 0:
            return sample
        else:
            return torch.rot90(sample, k, dims=plane)

    def __getitem__(self, idx):
        if self.augment:
            # 确定原始样本索引和旋转类型
            original_idx = idx // 24
            rotation_idx = idx % 24

            sample = torch.from_numpy(self.samples[original_idx].copy())
            label = torch.tensor(self.labels[original_idx], dtype=torch.float32).unsqueeze(0)

            # 应用旋转
            sample = self._rotate_sample(sample, rotation_idx)
        else:
            sample = torch.from_numpy(self.samples[idx])
            label = torch.tensor(self.labels[idx], dtype=torch.float32).unsqueeze(0)

        return sample, label


class RandomAugmentedH5Dataset(Dataset):
    """
    Load from data.h5 file with random rotation augmentation (one rotation per call)

    This is more memory-efficient as it only generates one rotation per sample access,
    randomly selected from the 24 possible rotations.
    """

    def __init__(self, h5_path, split='train', augment=True):
        """
        Args:
            h5_path: Path to data.h5 file
            split: 'train', 'valid', or 'test'
            augment: If True, apply random rotation augmentation
        """
        import h5py

        with h5py.File(h5_path, 'r') as f:
            self.samples = f[f'{split}_x'][:]
            self.labels = f[f'{split}_y'][:]

        # Convert from (N, H, W, D, C) to (N, C, H, W, D)
        self.samples = np.transpose(self.samples, (0, 4, 1, 2, 3))
        self.samples = self.samples.astype(np.float32)
        self.labels = self.labels.astype(np.float32)

        self.augment = augment

        if self.augment:
            # 张量形状是 (C, H, W, D)，维度索引: 0=C, 1=H, 2=W, 3=D
            # 在空间维度上旋转
            self.rotation_planes = list(permutations([1, 2, 3], 2))
            print(f"随机旋转增强已启用: 训练时每个样本随机选择24种旋转之一")

    def __len__(self):
        return len(self.samples)

    def _random_rotate_sample(self, sample):
        """随机应用24种旋转中的一种"""
        if not self.augment:
            return sample

        rotation_idx = np.random.randint(0, 24)
        plane_idx = rotation_idx // 4
        k = rotation_idx % 4

        plane = self.rotation_planes[plane_idx]

        if k == 0:
            return sample
        else:
            return torch.rot90(sample, k, dims=plane)

    def __getitem__(self, idx):
        sample = torch.from_numpy(self.samples[idx].copy())
        label = torch.tensor(self.labels[idx], dtype=torch.float32).unsqueeze(0)

        if self.augment:
            sample = self._random_rotate_sample(sample)

        return sample, label