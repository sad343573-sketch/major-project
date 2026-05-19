import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import os
import matplotlib.pyplot as plt
import numpy as np
import time
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from tqdm import tqdm
import json
import pandas as pd
from tabulate import tabulate
import collections

from dataset_loader import get_dataloader
from object_detection import ObjectDetectorExtractor
from conceptnet_graph import ConceptNetGraph
from model_kg_novelty import ImageCaptioningKGDualAttnModel

# Ensure NLTK resources for METEOR
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')

class MetricsTracker:
    def __init__(self):
        self.history = [] # List of dicts per epoch
        
    def calculate_all(self, references, hypothesis):
        """
        references: List of reference tokens
        hypothesis: List of generated tokens
        """
        smoothie = SmoothingFunction().method4
        
        # BLEU scores
        b1 = sentence_bleu([references], hypothesis, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        b2 = sentence_bleu([references], hypothesis, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        b3 = sentence_bleu([references], hypothesis, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
        b4 = sentence_bleu([references], hypothesis, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        
        # METEOR (NLTK implementation)
        try:
            m = meteor_score([references], hypothesis)
        except:
            m = 0.0
            
        # CIDEr Approximation (TF-IDF weighted n-gram overlap)
        # Simplified version for the demonstration
        c = self._approx_cider(references, hypothesis)
        
        return {
            'B1': round(b1, 4), 'B2': round(b2, 4), 
            'B3': round(b3, 4), 'B4': round(b4, 4), 
            'METEOR': round(m, 4), 'CIDEr': round(c, 4)
        }
        
    def _approx_cider(self, ref, hyp):
        # Simplified overlap-based metric as CIDEr usually requires corpus-level IDFs
        # We'll use a local Jaccard similarity for n-grams as a proxy for 'consensus'
        def get_ngrams(tokens, n):
            return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
        
        score = 0
        for n in range(1, 5):
            ref_ng = set(get_ngrams(ref, n))
            hyp_ng = set(get_ngrams(hyp, n))
            if not ref_ng: continue
            score += len(ref_ng.intersection(hyp_ng)) / len(ref_ng)
        return score / 4.0

    def add_epoch_results(self, epoch, loss, metrics):
        res = {'Epoch': epoch, 'Loss': round(loss, 4)}
        res.update(metrics)
        self.history.append(res)
        
    def print_table(self, file_path=None):
        out = "\n" + "="*50
        out += "\nACADEMIC PERFORMANCE METRICS OVER TIME"
        out += "\n" + "="*50
        out += "\n" + tabulate(self.history, headers="keys", tablefmt="github")
        out += "\n" + "="*50 + "\n"
        print(out)
        if file_path:
            with open(file_path, 'w') as f:
                f.write(out)

def train():
    # FORCE GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("WARNING: CUDA not found, running on CPU. Training will be slow.")
    else:
        print(f"CUDA initialized. Using GPU: {torch.cuda.get_device_name(0)}")
        
    # 1. Initialize BERT-Base Tokenizer & Modules
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    tracker = MetricsTracker()
    
    print("Preparing components (YOLO, ConceptNet, BERT-Base)...")
    extractor = ObjectDetectorExtractor(device=device)
    kg = ConceptNetGraph()
    model = ImageCaptioningKGDualAttnModel(vocab_size=tokenizer.vocab_size).to(device)
    
    # 2. Dataloader (Increase batch size if GPU memory allows)
    dataloader = get_dataloader("captions.txt", "Images", batch_size=8)
    
    optimizer = optim.AdamW(model.parameters(), lr=4e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    if not os.path.exists('checkpoints'): os.makedirs('checkpoints')
    
    num_epochs = 100
    milestones = [25, 50, 75, 100]
    best_cider = -1.0
    cider_at_50 = -1.0
    
    history_loss = []
    history_acc = [] # Track B4 as accuracy proxy
    
    print(f"Starting GPU-Accelerated training for up to {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for i, (img_paths, captions) in enumerate(pbar):
            batch_img = []
            batch_kg_ids = []
            batch_kg_mask = []
            batch_tgt_ids = []
            
            for b in range(len(img_paths)):
                if not os.path.exists(img_paths[b]): continue
                
                # Inference steps
                labels, features = extractor.process_image(img_paths[b], K=3)
                if labels is None: continue
                
                kw_str = kg.generate_keywords(kg.build_local_graph(labels["main"], labels["related"]))
                
                # Tokenize
                kg_enc = tokenizer(kw_str, padding='max_length', truncation=True, max_length=30, return_tensors="pt")
                tgt_enc = tokenizer(captions[b], padding='max_length', truncation=True, max_length=30, return_tensors="pt")
                
                batch_img.append(torch.stack([features["main"].squeeze()] + [f.squeeze() for f in features["related"]]))
                batch_kg_ids.append(kg_enc['input_ids'].squeeze())
                batch_kg_mask.append(kg_enc['attention_mask'].squeeze())
                batch_tgt_ids.append(tgt_enc['input_ids'].squeeze())

            if not batch_img: continue
            
            # Pad and Move to GPU
            max_obj = max(x.size(0) for x in batch_img)
            padded_imgs = []
            for x in batch_img:
                if x.size(0) < max_obj:
                    # Pad the first dimension (number of objects)
                    pad_size = max_obj - x.size(0)
                    padding = torch.zeros(pad_size, x.size(1)).to(device)
                    x = torch.cat([x.to(device), padding], dim=0)
                padded_imgs.append(x.to(device))
            batch_img_gpu = torch.stack(padded_imgs)
            
            batch_kg = torch.stack(batch_kg_ids).to(device)
            batch_kg_m = torch.stack(batch_kg_mask).to(device)
            batch_tgt = torch.stack(batch_tgt_ids).to(device)
            
            optimizer.zero_grad()
            logits = model(batch_img_gpu, batch_kg, batch_kg_m, batch_tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.shape[-1]), batch_tgt[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            if i > 30: break
            
        avg_loss = epoch_loss / (i + 1)
        history_loss.append(avg_loss)
        
        # Evaluate & Tabulate
        img_id, true_cap, gen_cap = evaluate_single(model, extractor, kg, tokenizer, device)
        metrics = tracker.calculate_all(true_cap.split(), gen_cap.split())
        tracker.add_epoch_results(epoch+1, avg_loss, metrics)
        history_acc.append(metrics['B4'])
        tracker.print_table('results_kg_novelty.txt')
        
        # Checkpoint milestones
        if (epoch+1) in milestones:
            torch.save(model.state_dict(), f"checkpoints/model_kg_novelty_milestone_{epoch+1}.pth")
            print(f" Milestone reached. Checkpoint saved.")
            
        # Best Checkpoint (by CIDEr)
        if metrics['CIDEr'] > best_cider:
            best_cider = metrics['CIDEr']
            torch.save(model.state_dict(), "checkpoints/best_model_kg_novelty_cider.pth")
            
        # Early Stopping Logic based on CIDEr improvement
        if (epoch + 1) == 50:
            cider_at_50 = best_cider
        elif (epoch + 1) == 75:
            if best_cider <= cider_at_50:
                print(f"\\n[Early Stopping] No CIDEr improvement from epoch 50 ({cider_at_50:.4f}) to 75 ({best_cider:.4f}). Stopping at 75.")
                break
            else:
                print(f"\\n[Continuing] CIDEr improved from epoch 50 ({cider_at_50:.4f}) to 75 ({best_cider:.4f}). Continuing to 100 epochs.")
                
    plot_final(history_loss, history_acc)
    torch.save(model.state_dict(), "checkpoints/final_model_kg_novelty.pth")

def evaluate_single(model, extractor, kg, tokenizer, device):
    model.eval()
    img_path = "Images/10815824_2997e03d76.jpg" # Fixed sample
    true_caption = "A blonde horse in the grass."
    
    if not os.path.exists(img_path): return "N/A", "", ""
    
    with torch.no_grad():
        labels, features = extractor.process_image(img_path, K=3)
        kw = kg.generate_keywords(kg.build_local_graph(labels["main"], labels["related"]))
        kg_enc = tokenizer(kw, return_tensors="pt").to(device)
        img_f = torch.stack([features["main"].squeeze()] + [f.squeeze() for f in features["related"]]).unsqueeze(0).to(device)
        
        gen_ids = [tokenizer.cls_token_id]
        for _ in range(25):
            tgt = torch.tensor([gen_ids]).to(device)
            logits = model(img_f, kg_enc['input_ids'], kg_enc['attention_mask'], tgt)
            nxt = logits.argmax(dim=-1)[:, -1].item()
            gen_ids.append(nxt)
            if nxt == tokenizer.sep_token_id: break
            
    gen_str = tokenizer.decode(gen_ids, skip_special_tokens=True)
    print(f"\n[SAMPLE EVAL] Image ID: {os.path.basename(img_path)}")
    print(f" Ref: {true_caption}")
    print(f" Gen: {gen_str}")
    return os.path.basename(img_path), true_caption, gen_str

def plot_final(losses, accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(losses, color='red', label='Total Loss')
    ax1.set_title('Training Loss Plateau')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    
    ax2.plot(accs, color='blue', label='BLEU-4 Accuracy')
    ax2.set_title('Academic BLEU-4 Accuracy Trend')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('performance_graphs_kg_novelty.png')
    print("Performance graphs saved to 'performance_graphs_kg_novelty.png'")
    plt.show()

if __name__ == "__main__":
    train()
