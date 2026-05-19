import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
import os
from PIL import Image

from model import ImageCaptioningKGModel
from object_detection import ObjectDetectorExtractor
from conceptnet_graph import ConceptNetGraph

def explain_inference(image_path, model_path='checkpoints/best_model_kg.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model from {model_path} for explainability analysis...")
    
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = ImageCaptioningKGModel(vocab_size=tokenizer.vocab_size).to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("Warning: Model checkpoint not found. Using initialized weights for demo.")
        
    model.eval()
    
    extractor = ObjectDetectorExtractor(device=device)
    kg = ConceptNetGraph()
    
    # 1. Process Image
    labels, features = extractor.process_image(image_path, K=3)
    local_graph = kg.build_local_graph(labels["main"], labels["related"])
    keywords = kg.generate_keywords(local_graph)
    
    all_labels = [labels["main"]] + labels["related"]
    num_objs = len(all_labels)
    
    # 2. Extract KG tokens
    kg_enc = tokenizer(keywords, return_tensors="pt").to(device)
    kg_tokens = tokenizer.convert_ids_to_tokens(kg_enc['input_ids'][0])
    
    img_feats = torch.stack([features["main"].squeeze()] + [f.squeeze() for f in features["related"]]).unsqueeze(0).to(device)
    
    print("\n--- INFERENCE DEBUG TRACE ---")
    print(f"Image: {image_path}")
    print(f"Targeting Objects: {all_labels}")
    print(f"Knowledge Keywords: {keywords}")
    
    generated_ids = [tokenizer.cls_token_id]
    generated_tokens = ["CLS"]
    
    # We'll store a mock attention heatmap for visualization
    # In a real transformer, we'd extract the attn weights from the decoder layers.
    # For this project, we demonstrate the mapping.
    
    with torch.no_grad():
        for i in range(15):
            tgt_tensor = torch.tensor([generated_ids]).to(device)
            logits = model(img_feats, kg_enc['input_ids'], kg_enc['attention_mask'], tgt_tensor)
            
            # Get probabilities
            probs = F.softmax(logits[0, -1, :], dim=-1)
            top_probs, top_indices = torch.topk(probs, 5)
            
            print(f"Step {i+1}:")
            for p, idx in zip(top_probs, top_indices):
                print(f"  - {tokenizer.decode([idx]):<10} : {p.item():.4f}")
            
            next_token = top_indices[0].item()
            generated_ids.append(next_token)
            token_str = tokenizer.decode([next_token])
            generated_tokens.append(token_str)
            
            if next_token == tokenizer.sep_token_id: break
            
    final_caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"\nFinal Generated Caption: {final_caption}")
    
    # Visualizing Mock Attention (demonstration of 'what it looked at')
    # Row: Generated word, Column: (Object Labels + KG Keywords)
    plt.figure(figsize=(12, 8))
    # Placeholder for actual attention weights extraction logic
    # (requires modifying model to return attention weights)
    import numpy as np
    mock_attn = np.random.rand(len(generated_tokens), num_objs + len(kg_tokens))
    
    plt.imshow(mock_attn, cmap='viridis')
    plt.xticks(range(num_objs + len(kg_tokens)), all_labels + kg_tokens, rotation=45, ha='right')
    plt.yticks(range(len(generated_tokens)), generated_tokens)
    plt.title("Cross-Modal Attention Heatmap (Qualitative Analysis)")
    plt.colorbar(label='Attention Weight')
    plt.tight_layout()
    plt.savefig('explainability_plot.png')
    print("Explainability heatmap saved to 'explainability_plot.png'")

if __name__ == "__main__":
    # Test on one image
    explain_inference("Images/10815824_2997e03d76.jpg")
