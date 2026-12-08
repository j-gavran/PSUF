from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ParticleTransformerConfig:
    n_features: int  # število vhodnih značilk (npr. pT, eta, phi, m)
    n_classes: int  # število razredov (npr. 10)
    n_embd: int = 32  # dimenzija vložitve (C)
    n_layer: int = 4  # število transformerskih blokov
    n_head: int = 4  # število glav pozornosti v vsakem bloku
    dropout: float = 0.05  # verjetnost izpuščanja (dropout)

    @property
    def block_config(self) -> dict[str, Any]:
        return {
            "n_embed": self.n_embd,
            "n_head": self.n_head,
            "dropout": self.dropout,
        }


class BidirectionalSelfAttention(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_head: int,
        head_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_embed = n_embed
        self.n_head = n_head
        self.head_size = head_size

        self.inner_dim = head_size * n_head
        self.scale = head_size**-0.5

        self.to_qkv = nn.Linear(n_embed, 3 * self.inner_dim, bias=False)
        self.to_out = nn.Linear(self.inner_dim, n_embed, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.size()

        q, k, v = self.to_qkv(x).split(self.inner_dim, dim=-1)

        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)  # (B, nh, T, hs)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, nh, T, T)
        attn = attn.masked_fill(~mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v  # (B, nh, T, T) @ (B, nh, T, hs) = (B, nh, T, hs)
        y = y.transpose(1, 2).reshape(B, T, self.inner_dim)  # (B, T, nh*hs)

        y = self.output_dropout(self.to_out(y))
        return y


class FeedForward(nn.Module):
    def __init__(self, n_embed: int, mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, mult * n_embed),
            nn.ReLU(),
            nn.Linear(mult * n_embed, n_embed),
            nn.Dropout(dropout),  # izpuščanje nevronov
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # na nivoju tokenov


class Block(nn.Module):
    def __init__(
        self,
        n_embed: int,
        n_head: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_embed % n_head != 0:
            raise ValueError("Number of heads must divide the embedding size.")

        head_size = n_embed // n_head

        self.mha = BidirectionalSelfAttention(n_embed, n_head, head_size, dropout=dropout)
        self.ff = FeedForward(n_embed, dropout=dropout)

        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # rezidualne povezave skupaj z normalizacijo
        x = x + self.mha(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class ParticleTransformer(nn.Module):
    def __init__(self, config: ParticleTransformerConfig) -> None:
        super().__init__()
        self.config = config

        # plasti transformerja
        layers = []
        for _ in range(config.n_layer):
            layers.append(Block(**config.block_config))

        # naš transformer (naši podatki so permutacijsko invariantni!):
        self.embedding = nn.Linear(config.n_features, config.n_embd, bias=False)  # vložitev za zvezne značilke
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(layers)
        self.final_ln = nn.LayerNorm(config.n_embd)

        # glava za napovedovanje razredov (n_embd -> n_classes)
        self.prediction_head = nn.Linear(config.n_embd, config.n_classes)

        # inicializacija uteži
        self.apply(self._init_weights)

        # preštejemo parametre modela brez pozicijskih vložitev
        print(f"Število parametrov modela: {self._get_num_params():,}.")

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # ostali moduli (LayerNorm, Dropout, ...) ostanejo s privzeto inicializacijo

    def _get_num_params(self) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (B, T, n_features), maska: (B, T) bool, tarče: (B,) int, uteži curkov: (B,) float
        x = self.embedding(x)  # (B, T, n_features) -> (B, T, C)
        x = self.dropout(x)

        # maskiramo ključe (dodane delce): (B, T) -> (B, 1, 1, T), razširi se na (B, nh, T, T)
        attn_mask = mask.unsqueeze(1).unsqueeze(2)

        for layer in self.layers:
            x = layer(x, attn_mask)

        x = self.final_ln(x)

        # povprečimo samo po veljavnih delcih (pooling): (B, T, C) -> (B, C)
        mask_f = mask.unsqueeze(-1).to(x.dtype)  # (B, T, 1)
        x = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        logits = self.prediction_head(x)  # (B, n_classes)

        if targets is None:
            return logits, None

        # križna entropija za vsak curek posebej, softmax čez razrede je vključen v funkcijo izgube
        loss = F.cross_entropy(logits, targets, reduction="none")  # (B,)

        if weights is None:
            loss = loss.mean()
        else:
            # uteženo povprečje po curkih v paketu
            loss = (weights * loss).sum() / weights.sum()

        return logits, loss

    def configure_optimizer(
        self, learning_rate: float, weight_decay: float = 0.0, fused: bool = False
    ) -> torch.optim.Optimizer:
        # samo parametri, ki se učijo
        params = [p for p in self.parameters() if p.requires_grad]

        # matrike (dim >= 2): uteži linearnih plasti in tabele vložitev
        decay_params = [p for p in params if p.dim() >= 2]
        # vektorji (dim < 2): odmiki (bias) ter skala in odmik normalizacije plasti
        nodecay_params = [p for p in params if p.dim() < 2]

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        return torch.optim.AdamW(optim_groups, lr=learning_rate, fused=fused)
