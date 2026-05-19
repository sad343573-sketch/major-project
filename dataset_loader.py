import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class ImageCaptionDataset(Dataset):
    def __init__(self, captions_file, images_dir):
        self.images_dir = images_dir
        self.data = []
        
        # Using a more robust parser for the captions file
        try:
            # Flickr8k style: image,caption
            df = pd.read_csv(captions_file)
            for _, row in df.iterrows():
                # Some datasets use 'image' or 'image_name'
                img_col = 'image' if 'image' in df.columns else df.columns[0]
                cap_col = 'caption' if 'caption' in df.columns else df.columns[1]
                
                img_name = str(row[img_col])
                caption = str(row[cap_col])
                
                img_path = os.path.join(self.images_dir, img_name)
                if os.path.exists(img_path):
                    self.data.append((img_name, caption))
        except Exception as e:
            print(f"Error loading captions: {e}. Falling back to manual split.")
            with open(captions_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                start_idx = 1 if 'image' in lines[0] else 0
                for line in lines[start_idx:]:
                    parts = line.strip().split(',', 1)
                    if len(parts) == 2:
                        img_name, caption = parts
                        img_path = os.path.join(self.images_dir, img_name)
                        if os.path.exists(img_path):
                            self.data.append((img_name, caption))
                            
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        img_name, caption = self.data[idx]
        img_path = os.path.join(self.images_dir, img_name)
        return img_path, caption

def get_dataloader(captions_file, images_dir, batch_size=4, shuffle=True):
    dataset = ImageCaptionDataset(captions_file, images_dir)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda x: zip(*x))

if __name__ == "__main__":
    dataset = ImageCaptionDataset("captions.txt", "Images")
    print(f"Loaded {len(dataset)} valid image-caption pairs.")
    if len(dataset) > 0:
        print("Sample:", dataset[0])
