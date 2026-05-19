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
from tabulate import tabulate

from dataset_loader import get_dataloader
from object_detection import ObjectDetectorExtractor
from model_no_kg_novelty import ImageCaptioningNoKGSelfAttnModel

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt', quiet=True)

class MetricsTracker:
    def __init__(self):
        self.history = []
        
    def calculate_all(self, references, hypothesis):
        smoothie = SmoothingFunction().method4
        b1 = sentence_bleu([references], hypothesis, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        b2 = sentence_bleu([references], hypothesis, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        b3 = sentence_bleu([references], hypothesis, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
        b4 = sentence_bleu([references], hypothesis, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        
        try:
            m = meteor_score([references], hypothesis)
        except:
            m = 0.0
            
        c = self._approx_cider(references, hypothesis)
        
        return {
            'B1': round(b1, 4), 'B2': round(b2, 4), 
            'B3': round(b3, 4), 'B4': round(b4, 4), 
            'METEOR': round(m, 4), 'CIDEr': round(c, 4)
        }
        
    def _approx_cider(self, ref, hyp):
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
        out += "\nACADEMIC PERFORMANCE METRICS OVER TIME (NO KG)"
        out += "\n" + "="*50
        out += "\n" + tabulate(self.history, headers="keys", tablefmt="github")
        out += "\n" + "="*50 + "\n"
        print(out)
        if file_path:
            with open(file_path, 'w') as f:
                f.write(out)

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print("WARNING: CUDA not found, running on CPU. Training will be slow.")
    else:
        print(f"CUDA initialized. Using GPU: {torch.cuda.get_device_name(0)}")
        
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    tracker = MetricsTracker()
    
    print("Preparing components (YOLO, BERT-Base)...")
    extractor = ObjectDetectorExtractor(device=device)
    model = ImageCaptioningNoKGSelfAttnModel(vocab_size=tokenizer.vocab_size).to(device)
    
    dataloader = get_dataloader("captions.txt", "Images", batch_size=8)
    
    optimizer = optim.AdamW(model.parameters(), lr=4e-5)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    if not os.path.exists('checkpoints'): os.makedirs('checkpoints')
    
    num_epochs = 100
    milestones = [25, 50, 75, 100]
    best_cider = -1.0
    cider_at_50 = -1.0
    
    history_loss = []
    history_acc = []
    
    print(f"Starting GPU-Accelerated training for up to {num_epochs} epochs (NO KG)...")
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
        
        for i, (img_paths, captions) in enumerate(pbar):
            batch_img = []
            batch_tgt_ids = []
            
            for b in range(len(img_paths)):
                if not os.path.exists(img_paths[b]): continue
                
                labels, features = extractor.process_image(img_paths[b], K=3)
                if labels is None: continue
                
                tgt_enc = tokenizer(captions[b], padding='max_length', truncation=True, max_length=30, return_tensors="pt")
                
                batch_img.append(torch.stack([features["main"].squeeze()] + [f.squeeze() for f in features["related"]]))
                batch_tgt_ids.append(tgt_enc['input_ids'].squeeze())

            if not batch_img: continue
            
            max_obj = max(x.size(0) for x in batch_img)
            padded_imgs = []
            for x in batch_img:
                if x.size(0) < max_obj:
                    pad_size = max_obj - x.size(0)
                    padding = torch.zeros(pad_size, x.size(1)).to(device)
                    x = torch.cat([x.to(device), padding], dim=0)
                padded_imgs.append(x.to(device))
            batch_img_gpu = torch.stack(padded_imgs)
            
            batch_tgt = torch.stack(batch_tgt_ids).to(device)
            
            optimizer.zero_grad()
            logits = model(batch_img_gpu, batch_tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.shape[-1]), batch_tgt[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            if i > 30: break
            
        avg_loss = epoch_loss / (i + 1)
        history_loss.append(avg_loss)
        
        # Evaluate & Tabulate
        img_id, true_cap, gen_cap = evaluate_single(model, extractor, tokenizer, device)
        metrics = tracker.calculate_all(true_cap.split(), gen_cap.split())
        tracker.add_epoch_results(epoch+1, avg_loss, metrics)
        history_acc.append(metrics['B4'])
        tracker.print_table('results_no_kg_novelty.txt')
        
        if (epoch+1) in milestones:
            torch.save(model.state_dict(), f"checkpoints/model_no_kg_novelty_milestone_{epoch+1}.pth")
            
        if metrics['CIDEr'] > best_cider:
            best_cider = metrics['CIDEr']
            torch.save(model.state_dict(), "checkpoints/best_model_no_kg_novelty_cider.pth")
            
        if (epoch + 1) == 50:
            cider_at_50 = best_cider
        elif (epoch + 1) == 75:
            if best_cider <= cider_at_50:
                print(f"\\n[Early Stopping] No CIDEr improvement from epoch 50 ({cider_at_50:.4f}) to 75 ({best_cider:.4f}). Stopping at 75.")
                break
            else:
                print(f"\\n[Continuing] CIDEr improved from epoch 50 ({cider_at_50:.4f}) to 75 ({best_cider:.4f}). Continuing to 100 epochs.")
                
    plot_final(history_loss, history_acc)
    torch.save(model.state_dict(), "checkpoints/final_model_no_kg_novelty.pth")

def evaluate_single(model, extractor, tokenizer, device):
    model.eval()
    img_path = "Images/10815824_2997e03d76.jpg" 
    true_caption = "A blonde horse in the grass."
    
    if not os.path.exists(img_path): return "N/A", "", ""
    
    with torch.no_grad():
        labels, features = extractor.process_image(img_path, K=3)
        img_f = torch.stack([features["main"].squeeze()] + [f.squeeze() for f in features["related"]]).unsqueeze(0).to(device)
        
        gen_ids = [tokenizer.cls_token_id]
        for _ in range(25):
            tgt = torch.tensor([gen_ids]).to(device)
            logits = model(img_f, tgt)
            nxt = logits.argmax(dim=-1)[:, -1].item()
            gen_ids.append(nxt)
            if nxt == tokenizer.sep_token_id: break
            
    gen_str = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return os.path.basename(img_path), true_caption, gen_str

def plot_final(losses, accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(losses, color='red', label='Total Loss')
    ax1.set_title('Training Loss Plateau (No KG)')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    
    ax2.plot(accs, color='blue', label='BLEU-4 Accuracy')
    ax2.set_title('Academic BLEU-4 Accuracy Trend (No KG)')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('performance_graphs_no_kg_novelty.png')
    plt.show()

if __name__ == "__main__":
    train()
