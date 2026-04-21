"""
Slice-pair datasets for registration training and testing.

Supports two data sources:
  1. MONAI CacheDataset (NIfTI volumes) -- for multi-source pancreas data
  2. Raw numpy 3D volumes (.npy files)

All datasets return the same tuple:
  (frame1_input, frame2_input, frame1_target, frame2_target)
  each of shape (1, H, W) as float32 tensors.
"""

import os
import glob
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.transforms import cap_image, cap_to_01, gamma_contrast, random_crop_2d


def collate_drop_none(batch):
    """Collate function that drops None samples."""
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return torch.utils.data.dataloader.default_collate(batch)


# ============================================================
# MONAI-based dataset for NIfTI pancreas volumes
# ============================================================

class SlicePairFromCacheDataset(Dataset):
    """
    Wraps a MONAI CacheDataset of 3D volumes and samples random slice pairs.

    cached_ds returns dict: {"image": torch [1,H,W,Z] in [0,1], "source": ...}
    Output: (frame1_input, frame2_input, frame1_target, frame2_target) each [1,256,256]
    """

    def __init__(self, cached_ds, interval_choices=(2, 3, 4),
                 crop_size=256, seed=10):
        self.cached_ds = cached_ds
        self.interval_choices = interval_choices
        self.crop_size = crop_size
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.cached_ds)

    def __getitem__(self, idx):
        try:
            d = self.cached_ds[idx]
            img = d["image"]  # torch [1,H,W,Z] in [0,1]
            img_np = img.squeeze(0).cpu().numpy().astype(np.float32)  # [H,W,Z]

            Z = img_np.shape[-1]
            if Z < 5:
                return None

            dz = int(self.rng.choice(self.interval_choices))
            z1 = int(self.rng.randint(0, Z - dz))
            z2 = z1 + dz

            f1 = img_np[:, :, z1]
            f2 = img_np[:, :, z2]

            # Random resize [256..300]
            rs = int(self.rng.randint(256, 301))
            f1r = cv2.resize(f1, (rs, rs), interpolation=cv2.INTER_LINEAR)
            f2r = cv2.resize(f2, (rs, rs), interpolation=cv2.INTER_LINEAR)

            # Random crop 256
            f1c, f2c = random_crop_2d(f1r, f2r, self.crop_size, self.crop_size, self.rng)

            # Map [0,1] back to HU range [-300, 400] for augmentation
            f1_hu = f1c * 700 + (-300)
            f2_hu = f2c * 700 + (-300)

            low = int(self.rng.randint(-400, -199))
            high = int(self.rng.randint(300, 501))
            f1_in = cap_image(f1_hu, low, high)
            f2_in = cap_image(f2_hu, low, high)

            g1 = float(self.rng.uniform(0.5, 2.0))
            g2 = float(self.rng.uniform(0.5, 2.0))
            f1_in = gamma_contrast(f1_in, g1)
            f2_in = gamma_contrast(f2_in, g2)

            # Targets: clean [0,1]
            f1_t = f1c.astype(np.float32)
            f2_t = f2c.astype(np.float32)

            # To torch [1, 256, 256]
            frame1_input = torch.from_numpy(f1_in / 255.0).unsqueeze(0)
            frame2_input = torch.from_numpy(f2_in / 255.0).unsqueeze(0)
            frame1_target = torch.from_numpy(f1_t).unsqueeze(0)
            frame2_target = torch.from_numpy(f2_t).unsqueeze(0)

            return frame1_input, frame2_input, frame1_target, frame2_target

        except Exception as e:
            print(f"[SlicePairFromCacheDataset] error: {e}")
            return None


class TestVolumeFromCacheDataset(Dataset):
    """
    Wraps a MONAI CacheDataset for test-time evaluation.

    cached_ds yields: {"image": [1,H,W,Z], "label_full": [1,H,W,Z], "source": ...}
    Output: (img_vol_zhw, lab_full_zhw, lab_seed_zhw, seed_idx, z_start, z_end, case_id, source)
    """

    def __init__(self, cached_ds):
        self.cached_ds = cached_ds

    def __len__(self):
        return len(self.cached_ds)

    def __getitem__(self, idx):
        try:
            d = self.cached_ds[idx]
            img = d["image"].squeeze(0)       # [H,W,Z]
            lab = d["label_full"].squeeze(0)   # [H,W,Z]

            img_np = img.cpu().numpy().astype(np.float32)
            lab_np = (lab.cpu().numpy() > 0).astype(np.uint8)

            areas = lab_np.sum(axis=(0, 1))  # [Z]
            if areas.max() == 0:
                return None

            seed_idx = int(np.argmax(areas))
            pos = np.nonzero(areas > 0)[0]
            z_start, z_end = int(pos[0]), int(pos[-1])

            lab_seed = np.zeros_like(lab_np, dtype=np.uint8)
            lab_seed[:, :, seed_idx] = lab_np[:, :, seed_idx]

            # Reorder to [Z, H, W]
            img_z = np.moveaxis(img_np, -1, 0)
            lab_full_z = np.moveaxis(lab_np, -1, 0)
            lab_seed_z = np.moveaxis(lab_seed, -1, 0)

            case_id = d.get("case_id", "unknown_case")
            source = d.get("source", "unknown_source")

            return (
                torch.from_numpy(img_z),
                torch.from_numpy(lab_full_z),
                torch.from_numpy(lab_seed_z),
                seed_idx, z_start, z_end,
                case_id, source,
            )
        except Exception as e:
            print(f"[TestVolumeFromCacheDataset] error: {e}")
            return None


# ============================================================
# Numpy-based dataset for .npy 3D volumes
# ============================================================

class SlicePairNumpyDataset(Dataset):
    """
    Loads 3D numpy volumes (.npy) and samples random slice pairs.

    Each .npy file is a dict with key 'image' -> 3D array [H, W, Z].
    """

    def __init__(self, sources, interval_choices=(2, 3, 4),
                 crop_size=256, seed=10):
        self.interval_choices = interval_choices
        self.crop_size = crop_size
        self.rng = np.random.RandomState(seed)

        self.list_IDs = []
        self.info = {}
        self._build_index(sources)

    def __len__(self):
        return len(self.list_IDs)

    def __getitem__(self, idx):
        try:
            ID = self.list_IDs[idx]
            f1_idx = self.info[ID]['f1']
            f2_idx = self.info[ID]['f2']
            vol_path = self.info[ID]['vol']

            vol_dict = np.load(vol_path, allow_pickle=True).item()
            vol = vol_dict['image'].astype(np.float32)

            if vol.ndim != 3 or vol.shape[-1] <= max(f1_idx, f2_idx):
                return None

            frame1 = vol[:, :, f1_idx]
            frame2 = vol[:, :, f2_idx]

            # Resize
            rs = self.rng.randint(256, 301)
            frame1 = cv2.resize(frame1, (rs, rs), interpolation=cv2.INTER_LINEAR)
            frame2 = cv2.resize(frame2, (rs, rs), interpolation=cv2.INTER_LINEAR)

            # Random crop
            frame1, frame2 = random_crop_2d(
                frame1, frame2, self.crop_size, self.crop_size, self.rng
            )

            # Augmentation
            low = self.rng.randint(-400, -199)
            high = self.rng.randint(300, 501)
            f1_in = cap_image(frame1.copy(), low, high)
            f2_in = cap_image(frame2.copy(), low, high)
            f1_in = gamma_contrast(f1_in, float(self.rng.uniform(0.5, 2.0)))
            f2_in = gamma_contrast(f2_in, float(self.rng.uniform(0.5, 2.0)))

            # [1, H, W]
            frame1_input = torch.from_numpy(f1_in / 255.0).unsqueeze(0).float()
            frame2_input = torch.from_numpy(f2_in / 255.0).unsqueeze(0).float()
            frame1_target = torch.from_numpy(frame1).unsqueeze(0).float()
            frame2_target = torch.from_numpy(frame2).unsqueeze(0).float()

            return frame1_input, frame2_input, frame1_target, frame2_target

        except Exception as e:
            print(f"[SlicePairNumpyDataset] error: {e}")
            return None

    def _build_index(self, sources):
        npy_files = []
        for s in sources:
            if os.path.isdir(s):
                npy_files.extend(sorted(glob.glob(os.path.join(s, "*.npy"))))
            elif os.path.isfile(s) and s.endswith(".npy"):
                npy_files.append(s)

        count = 0
        for npy_file in npy_files:
            try:
                vol_dict = np.load(npy_file, allow_pickle=True).item()
                vol = vol_dict.get('image', None)
                if vol is None or vol.ndim != 3:
                    continue
                num_slices = vol.shape[-1]
                if num_slices < 4:
                    continue

                interval = int(self.rng.choice(self.interval_choices))
                for f in range(0, num_slices, interval + 1):
                    if f + interval < num_slices:
                        if self.rng.rand() < 0.5:
                            pair = {'vol': npy_file, 'f1': f, 'f2': f + interval}
                        else:
                            pair = {'vol': npy_file, 'f1': f + interval, 'f2': f}
                        self.info[count] = pair
                        self.list_IDs.append(count)
                        count += 1
            except Exception as e:
                print(f"[SlicePairNumpyDataset] Error loading {npy_file}: {e}")
                continue

        print(f"[SlicePairNumpyDataset] Total samples: {len(self.list_IDs)}")
        random.shuffle(self.list_IDs)
