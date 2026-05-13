import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, attention_dropout: float, use_rope: bool = True):
        super(MultiHeadSelfAttention, self).__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(attention_dropout)
        self.use_rope = use_rope

    def _maybe_build_rope_cache(self, seq_len: int, device: torch.device, base: float = 10000.0):
        # build and cache cos/sin as buffers to avoid recomputation per forward
        half = self.head_dim // 2
        need_rebuild = (
            (not hasattr(self, 'rope_cos')) or (self.rope_cos is None) or
            (self.rope_cos.device != device) or
            (self.rope_cos.size(0) != seq_len) or
            (self.rope_cos.size(1) != half)
        )
        if need_rebuild:
            inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
            t = torch.arange(seq_len, dtype=torch.float32, device=device)
            freqs = torch.einsum('t , d -> t d', t, inv_freq)
            cos = torch.cos(freqs)  # [T, half]
            sin = torch.sin(freqs)  # [T, half]
            # register/update buffers
            self.register_buffer('rope_cos', cos, persistent=False)
            self.register_buffer('rope_sin', sin, persistent=False)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D]
        B, H, T, D = x.shape
        half = D // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        # cos/sin: [T, half] -> [1,1,T,half]
        cos = cos.view(1, 1, T, half)
        sin = sin.view(1, 1, T, half)
        x_rotated_first = x1 * cos - x2 * sin
        x_rotated_second = x1 * sin + x2 * cos
        return torch.cat([x_rotated_first, x_rotated_second], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B,H,T,D]
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            assert (self.head_dim % 2) == 0, "RoPE requires even head_dim"
            self._maybe_build_rope_cache(T, x.device)
            q = self._apply_rope(q, self.rope_cos, self.rope_sin)
            k = self._apply_rope(k, self.rope_cos, self.rope_sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(context)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, attention_dropout: float, ff_mult: int, dropout: float, use_rope: bool = True):
        super(TransformerBlock, self).__init__()
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads, attention_dropout, use_rope=use_rope)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * ff_mult, hidden_size),
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN: apply LN before sublayer, then residual add
        x = x + self.dropout(self.attn(self.norm1(x)))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size: int):
        super(AttentionPooling, self).__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        q = self.query.expand(B, -1, -1)
        scores = torch.matmul(q, x.transpose(1, 2)).squeeze(1) / math.sqrt(C)
        weights = F.softmax(scores, dim=-1).unsqueeze(1)
        pooled = torch.bmm(weights, x).squeeze(1)
        return pooled


class WristModel_v7(nn.Module):
    def __init__(
        self,
        input_size: int = 33,
        hidden_size: int = 224,
        num_layers: int = 2,
        num_transformer_layers: int = 1,
        num_heads: int = 4,
        attention_dropout: float = 0.1,
        ff_mult: int = 4,
        dropout: float = 0.35,
        num_classes: int = 3,
        bidirectional: bool = True,
        use_rope: bool = True,
    ):
        super(WristModel_v7, self).__init__()

        # CNN frontend to capture local temporal patterns before recurrent/attention modules
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=hidden_size, kernel_size=5, padding=2)
        self.conv_act = nn.GELU()
        self.conv_dropout = nn.Dropout(dropout)
        self.post_conv_norm = nn.LayerNorm(hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out_dim = hidden_size * (2 if bidirectional else 1)
        self.lstm_proj = nn.Linear(lstm_out_dim, hidden_size)

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, attention_dropout, ff_mult, dropout, use_rope=use_rope)
            for _ in range(num_transformer_layers)
        ])
        self.pool = AttentionPooling(hidden_size)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes),
        )

    def forward(self, x: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
        # x: [batch, time, features]
        assert x.size(-1) == 33
        # CNN frontend expects [batch, channels, time]
        x = x.transpose(1, 2)
        x = self.conv_dropout(self.conv_act(self.conv1(x)))
        x = self.conv_dropout(self.conv_act(self.conv2(x)))
        x = x.transpose(1, 2)  # back to [batch, time, hidden]
        x = self.post_conv_norm(x)

        lstm_out, _ = self.lstm(x)
        x = self.lstm_proj(lstm_out)
        for blk in self.transformer_blocks:
            x = blk(x)
        g = self.pool(x)
        logits = self.classifier(g)
        if return_logits:
            return logits
        return F.log_softmax(logits, dim=1)


