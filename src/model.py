from __future__ import annotations

import torch
from torch import nn


class ScratchTransformer(nn.Module):
    """Small encoder–decoder Transformer; tokenizer is supplied separately."""

    def __init__(self, vocab_size: int, pad_id: int, d_model: int = 256,
                 heads: int = 4, layers: int = 4, ff: int = 1024, max_len: int = 256):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position = nn.Embedding(max_len, d_model)
        self.transformer = nn.Transformer(d_model=d_model, nhead=heads,
            num_encoder_layers=layers, num_decoder_layers=layers,
            dim_feedforward=ff, batch_first=True, norm_first=False)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src_pos = torch.arange(src.size(1), device=src.device).unsqueeze(0)
        tgt_pos = torch.arange(tgt.size(1), device=tgt.device).unsqueeze(0)
        src_emb = self.embedding(src) + self.position(src_pos)
        tgt_emb = self.embedding(tgt) + self.position(tgt_pos)
        causal = torch.triu(torch.ones(tgt.size(1), tgt.size(1), dtype=torch.bool, device=tgt.device), diagonal=1)
        states = self.transformer(src_emb, tgt_emb, tgt_mask=causal,
            src_key_padding_mask=src.eq(self.pad_id),
            tgt_key_padding_mask=tgt.eq(self.pad_id),
            memory_key_padding_mask=src.eq(self.pad_id))
        return self.output(states)
