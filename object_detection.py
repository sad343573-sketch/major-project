import torch
import torchvision.models as models
import torchvision.transforms as transforms
from ultralytics import YOLO
import cv2
import numpy as np

class ObjectDetectorExtractor:
    def __init__(self, device='cpu'):
        self.device = device
        # Initialize YOLOv8
        self.yolo = YOLO("yolov8n.pt")
        
        # Initialize ResNet for feature extraction
        self.resnet = models.resnet50(pretrained=True).to(self.device)
        self.resnet.eval()
        # Remove final classification layer to get feature vectors
        self.feature_extractor = torch.nn.Sequential(*(list(self.resnet.children())[:-1]))
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def process_image(self, image_path, K=3):
        """
        Processes an image to find the main object and K related objects.
        Returns labels and their feature vectors.
        """
        img = cv2.imread(image_path)
        if img is None:
            return None, None
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # YOLO inference
        results = self.yolo(img_rgb, verbose=False)
        boxes = results[0].boxes
        
        if len(boxes) == 0:
            return {"main": "image", "related": []}, {"main": torch.zeros(2048), "related": []}
            
        # Calculate areas to find main object
        areas = []
        parsed_objects = []
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            area = (x2 - x1) * (y2 - y1)
            cls_id = int(box.cls[0].cpu().item())
            class_name = results[0].names[cls_id]
            
            # Crop image
            crop = img_rgb[int(y1):int(y2), int(x1):int(x2)]
            if crop.size == 0:
                continue
                
            input_tensor = self.transform(crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                features = self.feature_extractor(input_tensor).squeeze(-1).squeeze(-1) # Shape: (1, 2048)
                
            parsed_objects.append({
                "label": class_name,
                "area": area,
                "features": features.cpu(),
                "box": (x1, y1, x2, y2)
            })
            
        if not parsed_objects:
            return {"main": "image", "related": []}, {"main": torch.zeros(2048), "related": []}
            
        # Sort by area
        parsed_objects.sort(key=lambda x: x["area"], reverse=True)
        
        main_obj = parsed_objects[0]
        # In a real model, attention mechanism would pick the top K most related.
        # Here as a proxy we take the next K largest objects.
        related_objs = parsed_objects[1:K+1]
        
        labels = {
            "main": main_obj["label"],
            "related": [obj["label"] for obj in related_objs]
        }
        
        features = {
            "main": main_obj["features"],
            "related": [obj["features"] for obj in related_objs]
        }
        
        return labels, features

# Example usage for testing
if __name__ == "__main__":
    extractor = ObjectDetectorExtractor()
    print("Initialized YOLO and ResNet.")
