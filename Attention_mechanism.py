import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class ScaledDotProductAttention(nn.Module):
    """
    Compute attention weights and output:
    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
    Supports optional mask (e.g., padding mask or causal mask).
    """
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: Optional[torch.Tensor] = None):
        # Q: (batch, n_queries, d_k)
        # K: (batch, n_kv, d_k)
        # V: (batch, n_kv, d_v)
        d_k = Q.size(-1)
        # scores: (batch, n_queries, n_kv)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)

        if mask is not None:
            # mask: broadcastable to scores; usually contains -inf for masked positions or bool
            scores = scores.masked_fill(mask == 0,
            float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        # context: (batch, n_queries, d_v)
        context = torch.matmul(attn, V)
        return context, attn


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention wrapper:
    - project input H to K,V (and Q from decoder) via linear layers
    - split into heads, apply ScaledDotProductAttention per head, concat
    """
    def __init__(self, d_model: int, n_head: int, d_k: Optional[int] = None, d_v: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_k or (d_model // n_head)
        self.d_v = d_v or (d_model // n_head)

        # Linear projections
        self.W_q = nn.Linear(d_model, n_head * self.d_k, bias=False)
        self.W_k = nn.Linear(d_model, n_head * self.d_k, bias=False)
        self.W_v = nn.Linear(d_model, n_head * self.d_v, bias=False)

        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.fc = nn.Linear(n_head * self.d_v, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, q_input: torch.Tensor, kv_input: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        q_input: (batch, n_q, d_model)     -- decoder hidden (queries)
        kv_input: (batch, n_kv, d_model)   -- encoder hidden (keys & values)
        mask: optional, shape broadcastable to (batch, n_q, n_kv)
        """
        batch = q_input.size(0)

        # Project
        Q = self.W_q(q_input)   # (batch, n_q, n_head * d_k)
        K = self.W_k(kv_input)  # (batch, n_kv, n_head * d_k)
        V = self.W_v(kv_input)  # (batch, n_kv, n_head * d_v)

        # Split heads
        def split_heads(x, d_head):
            # from (batch, seq, n_head * d_head) -> (batch, n_head, seq, d_head)
            return x.view(batch, -1, self.n_head, d_head).transpose(1, 2)

        Qh = split_heads(Q, self.d_k)  # (batch, n_head, n_q, d_k)
        Kh = split_heads(K, self.d_k)  # (batch, n_head, n_kv, d_k)
        Vh = split_heads(V, self.d_v)  # (batch, n_head, n_kv, d_v)

        # If mask provided, expand to heads: assume mask (batch, n_q, n_kv)
        if mask is not None:
            mask = mask.unsqueeze(1)  # -> (batch, 1, n_q, n_kv) to broadcast to heads

        # Apply scaled dot-product attention per head
        # We'll merge batch & head dims for efficiency in attention call
        bh = batch * self.n_head
        Qh_ = Qh.contiguous().view(bh, Qh.size(2), Qh.size(3))  # (batch*n_head, n_q, d_k)
        Kh_ = Kh.contiguous().view(bh, Kh.size(2), Kh.size(3))  # (batch*n_head, n_kv, d_k)
        Vh_ = Vh.contiguous().view(bh, Vh.size(2), Vh.size(3))  # (batch*n_head, n_kv, d_v)

        if mask is not None:
            mask_ = mask.repeat(1, self.n_head, 1, 1).view(bh, mask.size(2), mask.size(3))
        else:
            mask_ = None

        context_, attn = self.attention(Qh_, Kh_, Vh_, mask_)  # context_: (batch*n_head, n_q, d_v)

        # Restore shape: (batch, n_head, n_q, d_v)
        context = context_.view(batch, self.n_head, -1, self.d_v).transpose(1, 2).contiguous()
        # concat heads -> (batch, n_q, n_head * d_v)
        context = context.view(batch, context.size(1), -1)

        # final linear
        out = self.fc(context)
        out = self.dropout(out)

        # Add & Norm (residual with q_input)
        out = self.layer_norm(out + q_input)
        # attn: (batch*n_head, n_q, n_kv) -> restore to (batch, n_head, n_q, n_kv)
        attn = attn.view(batch, self.n_head, attn.size(1), attn.size(2))
        return out, attn
        

# --------------------------
# Demo: minh hoạ pipeline đơn giản
# --------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    batch = 2
    # Giả sử encoder có 4 tokens ("Tôi","ăn","cơm","tối")
    n_kv = 4
    # decoder đang hỏi 1 query (đang sinh từ đầu tiên), n_q = 1
    n_q = 1
    d_model = 32
    n_head = 4

    # Giả sử H (encoder hidden states) output từ encoder
    # H shape: (batch, n_kv, d_model)
    H = torch.randn(batch, n_kv, d_model)

    # Giả sử decoder hidden state cho vị trí cần sinh từ (Q source)
    # q_input shape: (batch, n_q, d_model)
    q_input = torch.randn(batch, n_q, d_model)

    mha = MultiHeadAttention(d_model=d_model, n_head=n_head, dropout=0.0)
    context_out, attn_weights = mha(q_input=q_input, kv_input=H, mask=None)

    print("Output context shape:", context_out.shape)  # (batch, n_q, d_model)
    print("Attention weights shape:", attn_weights.shape)  # (batch, n_head, n_q, n_kv)

    # Show attention weights (softmax over last dim sums to 1)
    # For batch[0], head[0], query 0
    print("Example attention probs (batch 0, head 0):", attn_weights[0,0,0].detach().cpu().numpy())
    print("Sum should be 1.0 ->", attn_weights[0,0,0].sum().item())
