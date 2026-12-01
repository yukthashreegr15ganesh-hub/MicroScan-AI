import os
import glob
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class MicroplasticDataset(Dataset):
    """
    PyTorch Dataset loading images from processed split directory:
    root_dir/split/0/ (No microplastic)
    root_dir/split/1/ (Microplastic present)
    """
    def __init__(self, root_dir="ml/dataset/processed", split="train", transform=None):
        self.root_dir = root_dir
        self.split = split
        self.samples = []
        
        # Mean and Std for normalization
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        
        if transform is not None:
            self.transform = transform
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std)
            ])
            
        split_dir = os.path.join(root_dir, split)
        for label_str in ["0", "1"]:
            class_folder = os.path.join(split_dir, label_str)
            if not os.path.exists(class_folder):
                continue
            for img_name in os.listdir(class_folder):
                if img_name.lower().endswith((".png", ".jpg", ".jpeg", ".tif")):
                    img_path = os.path.join(class_folder, img_name)
                    self.samples.append((img_path, int(label_str)))
                    
        print(f"[{split.upper()}] Loaded {len(self.samples)} samples ({sum(1 for _, l in self.samples if l == 1)} MP, {sum(1 for _, l in self.samples if l == 0)} NMP)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        tensor = self.transform(img)
        return tensor, torch.tensor(label, dtype=torch.long)
