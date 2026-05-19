import torch
import torch.nn as nn
import math
from transformers import AutoModel, AutoConfig

class DualAttentionFusion(nn.Module):
    """
    Novelty: Dual Cross-Attention Fusion layer.
    Vision explicitly attends to Knowledge Graph, and KG attends to Vision,
    before passing into the decoder. This ensures semantic reasoning is deeply
    embedded into the spatial vectors.
    """
    def __init__(self, d_model, nhead=8):
        super(DualAttentionFusion, self).__init__()
        self.vis_queries_kg = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.kg_queries_vis = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, vis_mem, kg_mem):
        # Visual features attend to semantic KG features
        vis_refined, _ = self.vis_queries_kg(vis_mem, kg_mem, kg_mem)
        vis_out = self.norm1(vis_mem + vis_refined)
        
        # Semantic KG features attend to Visual features
        kg_refined, _ = self.kg_queries_vis(kg_mem, vis_mem, vis_mem)
        kg_out = self.norm2(kg_mem + kg_refined)
        
        # Concatenate along sequence dimension as the memory bank for the Decoder
        memory = torch.cat([vis_out, kg_out], dim=1)
        return memory

class ImageCaptioningKGDualAttnModel(nn.Module):
    def __init__(self, vocab_size, d_model=768, nhead=12, num_layers=6, max_seq_len=100):
        super(ImageCaptioningKGDualAttnModel, self).__init__()
        
        self.d_model = d_model
        
        self.bert = AutoModel.from_pretrained("bert-base-uncased")
        for param in self.bert.parameters():
            param.requires_grad = False
            
        self.visual_proj = nn.Linear(2048, d_model)
        
        # Novelty Module
        self.dual_attn_fusion = DualAttentionFusion(d_model, nhead=8)
        
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        self.caption_embedding = nn.Embedding(vocab_size, d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=3072, 
            dropout=0.1, 
            activation='relu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, img_features, kg_input_ids, kg_attention_mask, tgt_input_ids, tgt_padding_mask=None):
        # 1. Extract KG Context
        kg_outputs = self.bert(input_ids=kg_input_ids, attention_mask=kg_attention_mask)
        kg_mem = kg_outputs.last_hidden_state # (B, kg_seq_len, 768)
        
        # 2. Process Visual Features
        vis_mem = self.visual_proj(img_features) # (B, num_objects, 768)
        
        # 3. Novelty Fusion
        memory = self.dual_attn_fusion(vis_mem, kg_mem)
        
        # 4. Decoder
        tgt_emb = self.caption_embedding(tgt_input_ids)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        tgt_mask = self.generate_square_subsequent_mask(tgt_input_ids.size(1)).to(tgt_input_ids.device)
        
        output = self.transformer_decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask
        )
        
        # 5. Output
        logits = self.fc_out(output)
        return logits

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

if __name__ == "__main__":
    model = ImageCaptioningKGDualAttnModel(vocab_size=30522)
    b, n, d_in = 2, 4, 2048
    img = torch.randn(b, n, d_in)
    kg_idx = torch.randint(0, 1000, (b, 10))
    kg_mask = torch.ones(b, 10)
    tgt_idx = torch.randint(0, 1000, (b, 12))
    
    out = model(img, kg_idx, kg_mask, tgt_idx)
    print("Output shape:", out.shape)
