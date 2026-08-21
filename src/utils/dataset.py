import os
import torch
import numpy as np
import torchvision.io as io
from torch.utils.data import Dataset
from PIL import Image

class KLADataset(Dataset):
    def __init__(self, data_dir, is_train=True):
        self.data_dir = data_dir
        self.is_train = is_train
        self.noisy_dir = os.path.join(data_dir, 'NoisyLR')
        
        # In inference mode, CleanGT might not exist
        if self.is_train:
            self.clean_dir = os.path.join(data_dir, 'CleanGT')
            self.files = sorted(os.listdir(self.clean_dir))
        else:
            self.files = sorted(os.listdir(self.noisy_dir))

    def __len__(self):
        return len(self.files)

    def load_file(self, filepath):
        if filepath.endswith('.npy'):
            tensor = torch.from_numpy(np.load(filepath)).float()
            # Add channel dimension if missing (H, W) -> (1, H, W)
            if tensor.dim() == 2:
                tensor = tensor.unsqueeze(0)
            return tensor
        else:
            # Load standard formats directly as FloatTensors
            return io.read_image(filepath).float() / 255.0

    def __getitem__(self, idx):
        filename = self.files[idx]
        noisy_path = os.path.join(self.noisy_dir, filename)
        noisy_img = self.load_file(noisy_path)
        
        if self.is_train:
            clean_path = os.path.join(self.clean_dir, filename)
            clean_img = self.load_file(clean_path)
            return noisy_img, clean_img, filename
        
        return noisy_img, filename
