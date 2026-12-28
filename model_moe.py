import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
from torch.nn.attention import sdpa_kernel, SDPBackend

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # RMSNorm: rescale by root mean square, no mean centering or bias
        x_float = x.float()
        x_norm = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_norm * self.weight.float()).to(dtype=x.dtype)

class Expert(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear( d_ff, d_model),
            nn.Dropout(dropout),
        )

    #public_forward = True
    def forward(self, x):
        #if self.training:
        #    return checkpoint_sequential(self.net, 1, x, use_reentrant=False)
        return self.net(x)

class Router(nn.Module):
    def __init__(self, d_model, num_experts, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x, valid_mask=None):
        # x shape: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.shape
        logits = self.gate(x) # (batch_size, seq_len, num_experts)

        # Top-k gating
        probs = F.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)

        # Re-normalize top-k weights
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Auxiliary Loss (Load Balancing)
        # Use bincount instead of histc for better performance on GPU
        #tokens_per_expert = torch.bincount(topk_indices.flatten(), minlength=self.num_experts).float() / (batch_size * seq_len * self.top_k)
        indices_one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).float()
        if valid_mask is None:
            valid_mask = torch.ones(
                (batch_size, seq_len), dtype=torch.bool, device=x.device
            )
        else:
            if valid_mask.shape != (batch_size, seq_len):
                raise ValueError("valid_mask must have shape (batch_size, seq_len)")
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)

        valid = valid_mask.to(dtype=probs.dtype)
        valid_count = valid.sum()
        denominator = valid_count.clamp_min(1.0)
        tokens_per_expert = (
            indices_one_hot * valid.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=(0, 1, 2)) / (denominator * self.top_k)
        avg_prob_per_expert = (probs * valid.unsqueeze(-1)).sum(dim=(0, 1)) / denominator
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * avg_prob_per_expert)
        # lightweight diagnostics, kept as tensors so the hot path
        # does not synchronize the GPU; get_router_stats() converts
        with torch.no_grad():
            usage = tokens_per_expert.detach()
            self.last_stats = {
                "min": usage.min(),
                "max": usage.max(),
                "cv": usage.std() / usage.mean().clamp_min(1e-8),
            }
        return topk_indices, topk_weights, aux_loss
    

class MoELayer(nn.Module):
    def __init__(self, d_model, d_ff, num_experts, top_k=2, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = Router(d_model, num_experts, top_k)
        self.experts = nn.ModuleList([Expert(d_model, d_ff, dropout=dropout) for _ in range(num_experts)])

    def forward(self, x, valid_mask=None):
        batch_size, seq_len, d_model = x.shape
        topk_indices, topk_weights, aux_loss = self.router(x, valid_mask=valid_mask)

        # Flatten batch and seq dimensions for processing
        flat_x = x.view(-1, d_model)
        flat_indices = topk_indices.view(-1, self.top_k)
        flat_weights = topk_weights.view(-1, self.top_k)
        if valid_mask is not None:
            flat_valid = valid_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
            flat_weights = flat_weights * flat_valid.unsqueeze(1).to(flat_weights.dtype)

        # Sort every (token, k) assignment by expert once, so each expert
        # gets one contiguous slice. The old loop ran torch.where +
        # .numel() per expert: numel() syncs the GPU, so 32 experts x
        # 14 MoE layers x 8 accum steps meant 3,584 pipeline-stalling
        # syncs per optimizer step. This version syncs once per layer
        # (the bincount .tolist()). Same parameters, same math, so
        # checkpoints load unchanged either way.
        flat_assignments = flat_indices.reshape(-1)
        order = torch.argsort(flat_assignments, stable=True)
        counts = torch.bincount(
            flat_assignments, minlength=self.num_experts
        ).tolist()
        token_idx = order // self.top_k
        expert_input = flat_x[token_idx]

        outputs = []
        start = 0
        for expert, count in zip(self.experts, counts):
            if count:
                outputs.append(expert(expert_input[start:start + count]))
            start += count
        expert_output = torch.cat(outputs, dim=0)

        expert_output = expert_output * flat_weights.reshape(-1)[order].unsqueeze(-1)
        # Undo the sort, then sum the top_k contributions per token.
        inverse_order = torch.empty_like(order)
        inverse_order[order] = torch.arange(order.numel(), device=x.device)
        combined_output = expert_output[inverse_order].view(
            -1, self.top_k, d_model
        ).sum(dim=1)

        return combined_output.view(batch_size, seq_len, d_model), aux_loss


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1, max_seq_len=2048, rope_theta=50000.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        assert self.d_k % 2 == 0  # RoPE rotates dimension pairs

        # Fused QKV projection to speed up compute
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        self.dropout = dropout

        # RoPE: precompute cos/sin for every position up to max_seq_len
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.d_k, 2).float() / self.d_k))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, d_k / 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, d_k)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def apply_rope(self, x, seq_len):
        # x shape: (batch_size, num_heads, seq_len, d_k)
        cos = self.rope_cos[:seq_len].view(1, 1, seq_len, self.d_k).to(dtype=x.dtype)
        sin = self.rope_sin[:seq_len].view(1, 1, seq_len, self.d_k).to(dtype=x.dtype)
        x_half = self.d_k // 2
        x_rotated = torch.cat((-x[..., x_half:], x[..., :x_half]), dim=-1)
        return x * cos + x_rotated * sin

    def forward(self, x, is_causal=True, attn_mask=None):
        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V in a single matrix multiplication, then split
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)

        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Apply RoPE to Q and K only, V is left untouched
        q = self.apply_rope(q, seq_len)
        k = self.apply_rope(k, seq_len)

        # Use PyTorch SDPA instead of manual attention implementation for better performance and memory efficiency
        
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                        SDPBackend.MATH,
                        SDPBackend.EFFICIENT_ATTENTION
        ], set_priority=True):
        
        #with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
            context = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                # explicit mask already encodes causality
                is_causal=is_causal and attn_mask is None
            )
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.out_linear(context)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_experts, top_k=2, dropout=0.1, use_moe=True, max_seq_len=2048, rope_theta=50000.0):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout, max_seq_len=max_seq_len, rope_theta=rope_theta)
        self.ln2 = RMSNorm(d_model)
        self.use_moe = use_moe
        if use_moe:
            self.moe = MoELayer(d_model, d_ff, num_experts, top_k, dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(d_ff, d_model)
            )

    def forward(self, x, is_causal=True, valid_mask=None, attn_mask=None):
        attn_out = self.attn(self.ln1(x), is_causal=is_causal, attn_mask=attn_mask)
        x = x + attn_out
        if self.use_moe:
            moe_out, aux_loss = self.moe(self.ln2(x), valid_mask=valid_mask)
            x = x + moe_out
            return x, aux_loss
        else:
            x = x + self.ffn(self.ln2(x))
            return x, x.new_zeros(1).squeeze() #torch.tensor(0.0, device=x.device)

class MoETransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, num_experts, max_seq_len=512, top_k=2, dropout=0.1, rope_theta=50000.0):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        # No learned positional embedding, position comes from RoPE in attention
        self.blocks = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, num_experts, top_k, dropout,
                                    use_moe=(i != 0 and i != num_layers - 1),  # dense first + last
                                    max_seq_len=max_seq_len, rope_theta=rope_theta)
                                    for i in range(num_layers)])

        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

        # Proper weight initialization. Without this, nn.Embedding
        # defaults to N(0, 1) and the tied head produces initial
        # logits with std ~sqrt(d_model), so the starting loss is
        # ~200 instead of ~ln(vocab_size) and early training is
        # wasted just shrinking the logit scale.
        self.apply(self._init_weights)
        # Scaled init for projections that write into the residual
        # stream (attention out, expert/dense MLP down), so residual
        # variance does not grow with depth.
        for name, submodule in self.named_modules():
            if isinstance(submodule, nn.Linear) and (
                name.endswith("attn.out_linear")
                or name.endswith(".net.2")   # Expert down projection
                or name.endswith(".ffn.3")   # dense MLP down projection
            ):
                torch.nn.init.normal_(
                    submodule.weight, mean=0.0,
                    std=0.02 / (2 * num_layers) ** 0.5)
            elif name.endswith("moe.router.gate"):
                # Extra-small gate init so initial routing is
                # near-uniform (aux loss starts at ~1.0)
                torch.nn.init.normal_(submodule.weight, mean=0.0, std=0.005)
        # Weight Tying: share weights between embedding and output
        # layer (after init, so the shared weight is initialized once)
        self.head.weight = self.token_emb.weight

    def _init_weights(self, module):
        # RMSNorm weights stay at ones.
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, valid_mask=None):
        batch_size, seq_len = idx.shape
        x = self.token_emb(idx)

        attn_mask = None
        if valid_mask is not None:
            # Mask padded keys so real tokens never attend to padding.
            # Pad queries may still attend to valid keys, which keeps
            # their attention rows non-empty (no NaNs); their outputs
            # are ignored downstream via labels/valid_mask.
            valid = valid_mask.to(device=idx.device, dtype=torch.bool)
            causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=idx.device).tril()
            attn_mask = causal.view(1, 1, seq_len, seq_len) & valid.view(batch_size, 1, 1, seq_len)

        total_aux_loss = 0
        num_moe_layers = 0
        for block in self.blocks:
            x, aux_loss = block(x, is_causal=True, valid_mask=valid_mask, attn_mask=attn_mask)
            total_aux_loss += aux_loss
            if block.use_moe:
                num_moe_layers += 1
        # Average over MoE layers so the aux weight does not scale with depth
        if num_moe_layers > 0:
            total_aux_loss = total_aux_loss / num_moe_layers

        x = self.ln_f(x)
        logits = self.head(x)
        #if targets is not None:
        #    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        #    loss = loss + 0.01 * total_aux_loss

        return logits, total_aux_loss

    def get_router_stats(self):
        stats = []

        for i, block in enumerate(self.blocks):
            if block.use_moe and hasattr(block.moe.router, "last_stats"):
                # convert to floats only here, outside the training hot path
                s = {k: v.item() for k, v in block.moe.router.last_stats.items()}
                stats.append((i, s))

        return stats

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.argmax(probs, dim=-1, keepdim=True)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

def get_batch(split, accel_device):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    device_type = accel_device
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    
    # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
    x, y = x.pin_memory().to(accel_device, non_blocking=True), y.pin_memory().to(accel_device, non_blocking=True)
    
    return x, y

if __name__ == "__main__":
    config = dict()
    vocab_size = config.get("vocab_size", 50304)
    d_model = config.get("d_model", 384)
    num_heads = config.get("num_heads", 16)
    d_ff = config.get("d_ff", 1024)
    num_layers = config.get("num_layers", 16)
    num_experts = config.get("num_experts", 16)
    batch_size = config.get("batch_size", 4)
    block_size = config.get("block_size", 2048)
    data_dir = config.get("data_dir", "./")
    model = MoETransformer(vocab_size, d_model, num_heads, d_ff, num_layers, num_experts, max_seq_len=block_size, top_k=2, dropout=0.2)
    print(f"# trainable parameters: {sum([p.numel() for p in model.parameters()])}")
    #import numpy as np
    #import os
    #X, y = get_batch("val", "cpu")
    #print(f"Sample data shapes:\t{X.shape}, {y.shape} ")