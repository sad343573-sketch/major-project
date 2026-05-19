"""
test_baseline_kg.py
====================
Full Testing & Evaluation for Variant 1: Baseline with Knowledge Graph (Gated Fusion)
- Loads best checkpoint
- Evaluates over the dataset, computing BLEU-1..4, METEOR, CIDEr per sample
- Plots training history curves from the saved results file
- Plots a bar chart of final averaged test metrics
- Displays 6 sample images with generated captions and per-image BLEU-1/BLEU-4
- Saves all outputs to files
"""

import torch
import torch.nn as nn
import os
import json
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from transformers import AutoTokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from tabulate import tabulate
from tqdm import tqdm
import pandas as pd

import nltk
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

from dataset_loader import ImageCaptionDataset
from object_detection import ObjectDetectorExtractor
from conceptnet_graph import ConceptNetGraph
from model import ImageCaptioningKGModel

# ─── Configuration ───────────────────────────────────────────────────────────
VARIANT_NAME = "Baseline_KG_copy"
CHECKPOINT_PATH = "checkpoints/best_model_cider.pth"
CAPTIONS_FILE = "captions.txt"
IMAGES_DIR = "Images"
RESULTS_LOG = "results_baseline_kg_copy.txt"
TEST_RESULTS_FILE = f"test_results_{VARIANT_NAME}.txt"
OUTPUT_DIR = f"test_outputs_{VARIANT_NAME}"
NUM_DISPLAY_IMAGES = 6
MAX_TEST_BATCHES = 1000  # test on this many batches (set to None for full)

# ─── Metrics Calculation ─────────────────────────────────────────────────────
def compute_metrics(references_tokens, hypothesis_tokens):
    """Compute all metrics for a single sample."""
    smoothie = SmoothingFunction().method4
    b1 = sentence_bleu([references_tokens], hypothesis_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
    b2 = sentence_bleu([references_tokens], hypothesis_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
    b3 = sentence_bleu([references_tokens], hypothesis_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
    b4 = sentence_bleu([references_tokens], hypothesis_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
    try:
        m = meteor_score([references_tokens], hypothesis_tokens)
    except:
        m = 0.0
    # Approximate CIDEr
    def get_ngrams(tokens, n):
        return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    c = 0
    for n in range(1, 5):
        ref_ng = set(get_ngrams(references_tokens, n))
        hyp_ng = set(get_ngrams(hypothesis_tokens, n))
        if not ref_ng: continue
        c += len(ref_ng.intersection(hyp_ng)) / len(ref_ng)
    c /= 4.0
    return {'B1': b1, 'B2': b2, 'B3': b3, 'B4': b4, 'METEOR': m, 'CIDEr': c}

# ─── Caption Generation ──────────────────────────────────────────────────────
def generate_caption(model, img_features, kg_enc, tokenizer, device, max_len=30):
    """Auto-regressively generate a caption for a single image."""
    model.eval()
    with torch.no_grad():
        gen_ids = [tokenizer.cls_token_id]
        for _ in range(max_len):
            tgt = torch.tensor([gen_ids]).to(device)
            logits = model(img_features, kg_enc['input_ids'], kg_enc['attention_mask'], tgt)
            nxt = logits.argmax(dim=-1)[:, -1].item()
            gen_ids.append(nxt)
            if nxt == tokenizer.sep_token_id:
                break
    return tokenizer.decode(gen_ids, skip_special_tokens=True)

# ─── Parse Training History ──────────────────────────────────────────────────
def parse_training_history(log_file):
    """Parse the tabulated training results file into lists of metric values."""
    if not os.path.exists(log_file):
        print(f"  [WARN] Training log '{log_file}' not found. Skipping training curves.")
        return None
    with open(log_file, 'r') as f:
        lines = f.readlines()
    # Find the table lines (they start with '|')
    table_lines = [l.strip() for l in lines if l.strip().startswith('|')]
    if len(table_lines) < 2:
        return None
    # First table line is the header
    headers = [h.strip() for h in table_lines[0].split('|') if h.strip()]
    # Skip separator line (second line with dashes)
    data_lines = table_lines[2:] if len(table_lines) > 2 else table_lines[1:]
    history = {h: [] for h in headers}
    for line in data_lines:
        vals = [v.strip() for v in line.split('|') if v.strip()]
        if len(vals) != len(headers):
            continue
        for h, v in zip(headers, vals):
            try:
                history[h].append(float(v))
            except ValueError:
                history[h].append(0.0)
    return history

# ─── Plot Training Curves ────────────────────────────────────────────────────
def plot_training_curves(history, save_path):
    """Plot all metric curves from the training history in a publication-style figure."""
    if history is None:
        return
    epochs = history.get('Epoch', list(range(1, len(list(history.values())[0]) + 1)))
    metric_keys = [k for k in history.keys() if k not in ('Epoch',)]
    n_metrics = len(metric_keys)
    # Create subplot grid: Loss on first, the rest in remaining subplots
    cols = 3
    rows = (n_metrics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.5 * rows))
    axes = axes.flatten() if n_metrics > 1 else [axes]

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c', '#e67e22']
    for idx, key in enumerate(metric_keys):
        ax = axes[idx]
        color = colors[idx % len(colors)]
        ax.plot(epochs, history[key], color=color, linewidth=2, marker='o', markersize=3, label=key)
        ax.set_title(key, fontsize=13, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(key, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
    # Hide extra subplots
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle(f'Training Curves — {VARIANT_NAME}', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Training curves saved to '{save_path}'")

# ─── Plot Test Metrics Bar Chart ─────────────────────────────────────────────
def plot_test_metrics_bar(avg_metrics, save_path):
    """Bar chart of averaged test metrics."""
    keys = list(avg_metrics.keys())
    vals = list(avg_metrics.values())
    colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6']
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(keys, vals, color=colors[:len(keys)], edgecolor='black', linewidth=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'Test Evaluation Metrics — {VARIANT_NAME}', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(vals) * 1.25 if vals else 1)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Test metrics bar chart saved to '{save_path}'")

# ─── Display 6 Images with Captions ──────────────────────────────────────────
def plot_sample_images(sample_results, save_path):
    """Display a grid of 6 images with generated captions and per-image BLEU scores."""
    n = min(len(sample_results), NUM_DISPLAY_IMAGES)
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.3)
    for idx in range(n):
        s = sample_results[idx]
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        try:
            img = Image.open(s['img_path']).convert('RGB')
            ax.imshow(img)
        except:
            ax.text(0.5, 0.5, 'Image not found', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(
            f"BLEU-1: {s['B1']:.4f}  |  BLEU-4: {s['B4']:.4f}",
            fontsize=11, fontweight='bold', color='#2c3e50'
        )
        caption_text = f"Ref: {s['reference']}\nGen: {s['generated']}"
        ax.set_xlabel(caption_text, fontsize=9, wrap=True, labelpad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor('#3498db')
            spine.set_linewidth(2)
    fig.suptitle(f'Sample Qualitative Results — {VARIANT_NAME}', fontsize=16, fontweight='bold')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Sample images figure saved to '{save_path}'")

# ─── Main Test Function ──────────────────────────────────────────────────────
def test():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[{VARIANT_NAME}] Device: {device}")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = ImageCaptioningKGModel(vocab_size=tokenizer.vocab_size).to(device)
    if os.path.exists(CHECKPOINT_PATH):
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
        print(f"  Loaded checkpoint: {CHECKPOINT_PATH}")
    else:
        print(f"  [WARN] Checkpoint '{CHECKPOINT_PATH}' not found! Using random weights.")
    model.eval()

    extractor = ObjectDetectorExtractor(device=device)
    kg = ConceptNetGraph()

    # Load dataset
    dataset = ImageCaptionDataset(CAPTIONS_FILE, IMAGES_DIR)
    print(f"  Dataset size: {len(dataset)} samples")

    # Build a map: image_name -> list of captions (for multi-ref evaluation)
    img_to_captions = {}
    for img_name, caption in dataset.data:
        img_to_captions.setdefault(img_name, []).append(caption)
    unique_images = list(img_to_captions.keys())
    random.seed(42)
    random.shuffle(unique_images)

    # ──── Phase 1: Full Evaluation ────────────────────────────────────────────
    print("\n  Phase 1: Running full evaluation...")
    all_metrics = []
    sample_results = []  # For displaying 6 images
    test_count = 0

    for img_name in tqdm(unique_images, desc="Testing"):
        img_path = os.path.join(IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            continue

        # Get reference captions
        ref_captions = img_to_captions[img_name]
        ref_caption = ref_captions[0]  # Use first caption as primary reference

        # Process image
        labels, features = extractor.process_image(img_path, K=3)
        if labels is None:
            continue

        # Build KG
        kw_str = kg.generate_keywords(kg.build_local_graph(labels["main"], labels["related"]))
        kg_enc = tokenizer(kw_str, return_tensors="pt").to(device)
        img_f = torch.stack(
            [features["main"].squeeze()] + [f.squeeze() for f in features["related"]]
        ).unsqueeze(0).to(device)

        # Generate caption
        gen_caption = generate_caption(model, img_f, kg_enc, tokenizer, device)

        # Compute metrics
        metrics = compute_metrics(ref_caption.split(), gen_caption.split())
        all_metrics.append(metrics)

        # Collect samples for display (first 6 unique images)
        if len(sample_results) < NUM_DISPLAY_IMAGES:
            sample_results.append({
                'img_path': img_path,
                'img_name': img_name,
                'reference': ref_caption,
                'generated': gen_caption,
                **metrics
            })

        test_count += 1
        if MAX_TEST_BATCHES and test_count >= MAX_TEST_BATCHES:
            break

    # ──── Phase 2: Aggregate & Save ───────────────────────────────────────────
    print(f"\n  Phase 2: Aggregating results over {len(all_metrics)} test samples...")
    avg_metrics = {}
    for key in ['B1', 'B2', 'B3', 'B4', 'METEOR', 'CIDEr']:
        avg_metrics[key] = round(np.mean([m[key] for m in all_metrics]), 4)

    # Print summary table
    summary = [["Metric", "Score"]]
    for k, v in avg_metrics.items():
        summary.append([k, f"{v:.4f}"])
    out = "\n" + "=" * 50 + "\n"
    out += f"  TEST EVALUATION RESULTS — {VARIANT_NAME}\n"
    out += "=" * 50 + "\n"
    out += tabulate(summary, headers="firstrow", tablefmt="github") + "\n"
    out += "=" * 50 + "\n\n"

    # Per-sample details for displayed images
    out += "SAMPLE QUALITATIVE RESULTS:\n"
    out += "-" * 50 + "\n"
    for s in sample_results:
        out += f"Image: {s['img_name']}\n"
        out += f"  Reference: {s['reference']}\n"
        out += f"  Generated: {s['generated']}\n"
        out += f"  BLEU-1: {s['B1']:.4f}  BLEU-4: {s['B4']:.4f}  METEOR: {s['METEOR']:.4f}  CIDEr: {s['CIDEr']:.4f}\n"
        out += "-" * 50 + "\n"

    print(out)
    with open(os.path.join(OUTPUT_DIR, TEST_RESULTS_FILE), 'w') as f:
        f.write(out)
    print(f"  Results saved to '{os.path.join(OUTPUT_DIR, TEST_RESULTS_FILE)}'")

    # ──── Phase 3: Plot Training Curves ───────────────────────────────────────
    print("\n  Phase 3: Plotting training history curves...")
    history = parse_training_history(RESULTS_LOG)
    plot_training_curves(history, os.path.join(OUTPUT_DIR, f"training_curves_{VARIANT_NAME}.png"))

    # ──── Phase 4: Plot Test Metrics Bar Chart ────────────────────────────────
    print("  Phase 4: Plotting test metrics bar chart...")
    plot_test_metrics_bar(avg_metrics, os.path.join(OUTPUT_DIR, f"test_metrics_{VARIANT_NAME}.png"))

    # ──── Phase 5: Display 6 Sample Images ────────────────────────────────────
    print("  Phase 5: Creating sample images display...")
    plot_sample_images(sample_results, os.path.join(OUTPUT_DIR, f"sample_images_{VARIANT_NAME}.png"))

    print(f"\n{'='*50}")
    print(f"  TESTING COMPLETE — {VARIANT_NAME}")
    print(f"  All outputs saved in: {OUTPUT_DIR}/")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    test()
