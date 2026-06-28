"""
GlaucomaNet — Hybrid CNN-Transformer
=====================================
Arsitektur:
  EfficientNet-B3 → Attention Pooling → Linear Projection
  → Transformer Encoder → Classification Head
"""
import os, sys
import torch
import torch.nn as nn
import timm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BACKBONE, FEAT_DIM, EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT


class GlaucomaNet(nn.Module):
    """
    Hybrid CNN-Transformer for glaucoma classification.

    Input : (B, 3, 224, 224)
    Output: (B, 2) — logits for [Normal, Glaucoma]
    """
    def __init__(self, pretrained=True):
        super().__init__()

        # 1. CNN Backbone
        self.backbone = timm.create_model(
            BACKBONE, pretrained=pretrained,
            features_only=False, num_classes=0, global_pool='')

        # 2. Attention Pooling
        self.attn_pool = nn.Sequential(
            nn.Conv2d(FEAT_DIM, EMBED_DIM, 1),
            nn.BatchNorm2d(EMBED_DIM),
            nn.GELU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(EMBED_DIM, 1, 1))

        # 3. Linear Projection
        self.proj = nn.Linear(FEAT_DIM, EMBED_DIM)

        # 4. Transformer Encoder
        self.transformer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM, nhead=NUM_HEADS,
            dim_feedforward=FF_DIM, dropout=DROPOUT,
            activation='gelu', batch_first=True, norm_first=True)

        # 5. Classification Head
        self.head = nn.Sequential(
            nn.LayerNorm(EMBED_DIM),
            nn.Dropout(0.4),
            nn.Linear(EMBED_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 2))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        feat   = self.backbone.forward_features(x)          # (B, 1536, H, W)
        attn   = torch.softmax(
            self.attn_pool(feat).flatten(2), dim=-1)        # (B, 1, HW)
        pooled = (feat.flatten(2) * attn).sum(-1)           # (B, 1536)
        tok    = self.proj(pooled).unsqueeze(1)              # (B, 1, 256)
        tok    = self.transformer(tok)                       # (B, 1, 256)
        return self.head(tok[:, 0])                          # (B, 2)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'  [Frozen] Trainable params: {n:,}')

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'  [Unfrozen] Trainable params: {n:,}')

    def get_param_groups(self, lr_backbone, lr_head, wd):
        return [
            {'params': self.backbone.parameters(),    'lr': lr_backbone, 'weight_decay': wd},
            {'params': self.attn_pool.parameters(),   'lr': lr_head,     'weight_decay': wd},
            {'params': self.proj.parameters(),        'lr': lr_head,     'weight_decay': wd},
            {'params': self.transformer.parameters(), 'lr': lr_head,     'weight_decay': wd},
            {'params': self.head.parameters(),        'lr': lr_head,     'weight_decay': wd},
        ]


if __name__ == '__main__':
    device = torch.device('mps' if torch.backends.mps.is_available()
                          else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    model = GlaucomaNet(pretrained=False).to(device)
    x = torch.randn(2, 3, 224, 224).to(device)
    out = model(x)
    total = sum(p.numel() for p in model.parameters())
    print(f'Output: {out.shape} | Params: {total:,}')
    print('Model OK!')
