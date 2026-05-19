import torch
import torch.nn as nn
import math

class ImageCaptioningModel(nn.Module):
    def __init__(self, vocab_size, d_model=768, nhead=12, num_layers=6, max_seq_len=100):
        super(ImageCaptioningModel, self).__init__()
        self.d_model = d_model
        
        # 1. Visual Projection
        # ResNet features are 2048, project to 768
        self.visual_proj = nn.Linear(2048, d_model)
        
        # 2. Transformer Decoder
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
        
        # 3. Output Head
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, img_features, tgt_input_ids, tgt_padding_mask=None):
        """
        img_features: (batch_size, num_objects, 2048)
        tgt_input_ids: (batch_size, tgt_len) - Caption tokens (Target)
        """
        # 1. Process Visual Features
        memory = self.visual_proj(img_features) # (B, num_objects, 768)
        
        # 2. Decoder
        tgt_emb = self.caption_embedding(tgt_input_ids)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        tgt_mask = self.generate_square_subsequent_mask(tgt_input_ids.size(1)).to(tgt_input_ids.device)
        
        output = self.transformer_decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask
        )
        
        # 3. Output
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
    model = ImageCaptioningModel(vocab_size=30522)
    b, n, d_in = 2, 4, 2048
    img = torch.randn(b, n, d_in)
    tgt_idx = torch.randint(0, 1000, (b, 12))
    out = model(img, tgt_idx)
    print("Output shape:", out.shape)
