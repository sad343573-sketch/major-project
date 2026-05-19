import torch
import torch.nn as nn
import math
from transformers import AutoModel, AutoConfig

class GatedFusion(nn.Module):
    """
    Novelty: Gated Multi-Modal Fusion layer to dynamically weigh 
    Visual features vs Knowledge Graph/Text features.
    """
    def __init__(self, d_model):
        super(GatedFusion, self).__init__()
        self.gate = nn.Linear(d_model * 2, d_model)
        self.sigmoid = nn.Sigmoid()
        self.proj_v = nn.Linear(d_model, d_model)
        self.proj_k = nn.Linear(d_model, d_model)

    def forward(self, visual_feat, kg_feat):
        # Assuming visual_feat and kg_feat are already projected to d_model
        # and represent the same sequence or are pooled.
        # In our case, we will use this to fuse contextual information.
        combined = torch.cat([visual_feat, kg_feat], dim=-1)
        g = self.sigmoid(self.gate(combined))
        fused = g * self.proj_v(visual_feat) + (1 - g) * self.proj_k(kg_feat)
        return fused

class ImageCaptioningKGModel(nn.Module):
    def __init__(self, vocab_size, d_model=768, nhead=12, num_layers=6, max_seq_len=100):
        super(ImageCaptioningKGModel, self).__init__()
        
        self.d_model = d_model
        
        # 1. Textual Encoder: BERT-Base (Upgraded from DistilBERT)
        self.bert = AutoModel.from_pretrained("bert-base-uncased")
        # Freeze BERT initially to stabilize training, can unfreeze later for fine-tuning
        for param in self.bert.parameters():
            param.requires_grad = False
            
        # 2. Visual Projection
        # ResNet features are 2048, project to BERT's 768
        self.visual_proj = nn.Linear(2048, d_model)
        
        # 3. Novelty: Gated Fusion
        self.gated_fusion = GatedFusion(d_model)
        
        # 4. Transformer Decoder
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_seq_len)
        self.caption_embedding = nn.Embedding(vocab_size, d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=3072, # Increased for BERT-Base capacity
            dropout=0.1, 
            activation='relu',
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # 5. Output Head
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, img_features, kg_input_ids, kg_attention_mask, tgt_input_ids, tgt_padding_mask=None):
        """
        img_features: (batch_size, num_objects, 2048)
        kg_input_ids: (batch_size, kg_seq_len) - BERT tokens for KG keywords
        tgt_input_ids: (batch_size, tgt_len) - Caption tokens (Target)
        """
        # 1. Extract KG Context using BERT-Base
        kg_outputs = self.bert(input_ids=kg_input_ids, attention_mask=kg_attention_mask)
        kg_mem = kg_outputs.last_hidden_state # (B, kg_seq_len, 768)
        
        # 2. Process Visual Features
        vis_mem = self.visual_proj(img_features) # (B, num_objects, 768)
        
        # 3. Fusion (Gated)
        # We use a combined memory for the decoder. 
        # To leverage gated fusion, we can fuse the mean of visual features with each KG token,
        # or vice-versa. Here, we'll concatenate them but apply gating to the visual features
        # relative to the global KG context.
        global_kg = kg_mem.mean(dim=1, keepdim=True).expand(-1, vis_mem.size(1), -1)
        fused_vis = self.gated_fusion(vis_mem, global_kg)
        
        # Final memory for decoder: [Fused Visual ; KG Content]
        memory = torch.cat([fused_vis, kg_mem], dim=1) # (B, num_objects + kg_seq_len, 768)
        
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
    # Sanity check
    model = ImageCaptioningKGModel(vocab_size=30522)
    print(f"Model initialized. Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # Dummy inputs
    b, n, d_in = 2, 4, 2048
    img = torch.randn(b, n, d_in)
    kg_idx = torch.randint(0, 1000, (b, 10))
    kg_mask = torch.ones(b, 10)
    tgt_idx = torch.randint(0, 1000, (b, 12))
    
    out = model(img, kg_idx, kg_mask, tgt_idx)
    print("Output shape:", out.shape) # Should be (2, 12, 30522)
