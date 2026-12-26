import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

import argparse
import glob
import json
import math
import pickle
import queue
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from model_moe import MoETransformer

try:
    import wandb
except ImportError:
    wandb = None
wandb_run_id = None  # set from checkpoint on resume, kept even if logging is off


class AsyncMultiSourceDataLoader:
    def __init__(self, data_dir, block_size, batch_size, data_sources, data_weights, queue_size=10, seed=1337):
        self.block_size = block_size
        self.batch_size = batch_size
        self.data_sources = data_sources
        self.data_weights = data_weights
        # Own RNG (not global random) so its state can go in the checkpoint;
        # separate val RNG so validation never perturbs training sampling.
        self.rng = random.Random(seed)
        self.val_rng = random.Random(seed + 1)

        # Persistent memmap handles; missing train file is an error,
        # missing val file just means no val loss for that source.
        self.train_memmaps = {}
        self.val_memmaps = {}
        for source in data_sources:
            path = os.path.join(data_dir, f'train{source}.bin')
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            self.train_memmaps[source] = np.memmap(path, dtype=np.uint16, mode='r')
            val_path = os.path.join(data_dir, f'val{source}.bin')
            if os.path.exists(val_path):
                self.val_memmaps[source] = np.memmap(val_path, dtype=np.uint16, mode='r')
            print(f"{source}: {len(self.train_memmaps[source])/1e9:.3f}B train tokens, "
                  f"val {'yes' if source in self.val_memmaps else 'MISSING'}")

        self.train_queue = queue.Queue(maxsize=queue_size)
        self.running = False
        self.train_thread = None

    # Started only after resume restores self.rng, otherwise the prefetched
    # batches replay the data sequence from the seed on every resume.
    def start(self):
        self.running = True
        self.train_thread = threading.Thread(target=self._producer, daemon=True)
        self.train_thread.start()

    def _sample_batch(self, memmaps, sources, weights, rng):
        # Source is sampled per sequence, not per micro-batch.
        xs, ys = [], []
        for _ in range(self.batch_size):
            data = memmaps[rng.choices(sources, weights=weights, k=1)[0]]
            i = rng.randrange(len(data) - self.block_size)
            xs.append(torch.from_numpy(data[i:i+self.block_size].astype(np.int64)))
            ys.append(torch.from_numpy(data[i+1:i+1+self.block_size].astype(np.int64)))
        x, y = torch.stack(xs), torch.stack(ys)
        if torch.cuda.is_available():
            x, y = x.pin_memory(), y.pin_memory()
        return x, y

    def _producer(self):
        while self.running:
            self.train_queue.put(self._sample_batch(
                self.train_memmaps, self.data_sources, self.data_weights, self.rng))

    def get_batch(self, split, device, source=None):
        if split == 'train':
            x, y = self.train_queue.get()
        else:
            x, y = self._sample_batch({source: self.val_memmaps[source]}, [source], [1.0], self.val_rng)
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)

    def close(self):
        self.running = False
        while self.train_thread is not None and self.train_thread.is_alive():
            try:
                self.train_queue.get(timeout=0.1)
            except queue.Empty:
                break


class ChunkedCrossEntropy(torch.autograd.Function):
    # Cross-entropy in fp32 chunks over flattened tokens, recomputing
    # softmax in backward. Plain CE materializes fp32 logits + saved
    # log-softmax (3.3GB each at 16K micro tokens) and OOMs a 40GB card;
    # this caps CE temporaries at chunk x vocab (~0.4GB) and saves
    # nothing fp32 for backward. Same mean loss/gradients as F.cross_entropy.
    @staticmethod
    def forward(ctx, logits, targets):
        ctx.save_for_backward(logits, targets)
        losses = [F.cross_entropy(logits[i:i+2048].float(), targets[i:i+2048], reduction='sum')
                  for i in range(0, targets.numel(), 2048)]
        return torch.stack(losses).sum() / targets.numel()

    @staticmethod
    def backward(ctx, grad_output):
        logits, targets = ctx.saved_tensors
        grad_logits = torch.empty_like(logits)
        for i in range(0, targets.numel(), 2048):
            probs = F.softmax(logits[i:i+2048].float(), dim=-1)
            probs[torch.arange(probs.size(0), device=probs.device), targets[i:i+2048]] -= 1.0
            grad_logits[i:i+2048] = (probs * (grad_output / targets.numel())).to(logits.dtype)
        return grad_logits, None


def cross_entropy(logits, targets):
    return ChunkedCrossEntropy.apply(logits.view(-1, logits.size(-1)), targets.view(-1))


# WSD schedule as a pure function of tokens seen (the notebook cosine
# horizon was in micro-iters but stepped per optimizer step, so LR only
# traversed 25% of the curve). Warmup from 10% of peak, stable, then
# cosine decay over the last decay_tokens to min_lr.
def get_lr(tokens_seen):
    warmup_tokens = warmup_steps * tokens_per_step
    if tokens_seen < warmup_tokens:
        return lr * (0.1 + 0.9 * tokens_seen / warmup_tokens)
    if tokens_seen < total_tokens - decay_tokens:
        return lr
    if tokens_seen >= total_tokens:
        return min_lr
    frac = (tokens_seen - (total_tokens - decay_tokens)) / decay_tokens
    return min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * frac))


def save_checkpoint(model, optimizer, loader, iter_num, opt_step, tokens_seen):
    # Full resumable state, atomic write, keep latest keep_checkpoints.
    # RNG states are byte tensors so weights_only=True loads work. Loader
    # RNG is ahead by up to queue_size prefetched batches, so a resume
    # skips at most that many micro-batches instead of replaying sessions.
    ckpt_state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter_num": iter_num,
        "opt_step": opt_step,
        "tokens_seen": tokens_seen,
        "wandb_run_id": wandb.run.id if wandb is not None and wandb.run is not None else wandb_run_id,
        "rng_state": {
            "python": torch.ByteTensor(list(pickle.dumps(random.getstate()))),
            "numpy": torch.ByteTensor(list(pickle.dumps(np.random.get_state()))),
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": torch.ByteTensor(list(pickle.dumps(loader.rng.getstate()))),
        },
    }
    save_path = os.path.join(model_dir, f'ckpt_{tokens_seen}.pt')
    torch.save(ckpt_state, save_path + ".tmp")
    os.replace(save_path + ".tmp", save_path)
    ckpts = sorted(glob.glob(os.path.join(model_dir, 'ckpt_*.pt')), key=os.path.getmtime)
    for old in ckpts[:-keep_checkpoints]:
        os.remove(old)
    print(f'checkpoint saved: {save_path}')
    return save_path


def training_fn(model, optimizer, loader, stop_tokens, resume_ckpt=None, resume_tokens=None):
    global wandb, wandb_run_id
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    iter_num, opt_step, tokens_seen = 0, 0, 0
    if resume_ckpt:
        loaded = torch.load(resume_ckpt, weights_only=True, map_location='cpu')
        if isinstance(loaded, dict) and "model" in loaded:
            model.load_state_dict(loaded["model"])
            optimizer.load_state_dict(loaded["optimizer"])
            iter_num, opt_step = loaded["iter_num"], loaded["opt_step"]
            tokens_seen = loaded["tokens_seen"]
            wandb_run_id = loaded.get("wandb_run_id")
            rng_state = loaded.get("rng_state")
            if rng_state:
                random.setstate(pickle.loads(bytes(rng_state["python"].tolist())))
                np.random.set_state(pickle.loads(bytes(rng_state["numpy"].tolist())))
                torch.set_rng_state(rng_state["torch"])
                if torch.cuda.is_available() and rng_state.get("torch_cuda"):
                    torch.cuda.set_rng_state_all(rng_state["torch_cuda"])
                if "loader" in rng_state:
                    loader.rng.setstate(pickle.loads(bytes(rng_state["loader"].tolist())))
                elif tokens_seen > 0:
                    # Checkpoint predates loader-RNG saving; offset the seed
                    # by progress so sampling does not replay from the start.
                    loader.rng.seed(seed + tokens_seen)
        else:
            # Old weights-only checkpoint, optimizer/schedule start fresh.
            model.load_state_dict(loaded)
            tokens_seen = resume_tokens or 0
            opt_step = tokens_seen // tokens_per_step
            if tokens_seen > 0:
                loader.rng.seed(seed + tokens_seen)
        print(f"Resumed from {resume_ckpt} at tokens {tokens_seen/1e9:.3f}B, iter {iter_num}")
    if resume_tokens is not None and resume_ckpt:
        tokens_seen = resume_tokens
        opt_step = tokens_seen // tokens_per_step

    # Curves vs iter_num (step=iter_num below); tokens_seen also logged
    # so the x-axis can be switched to tokens in the wandb UI. A resumed
    # checkpoint reattaches to its wandb run, so dead Colab sessions and
    # the 16K extension continue the same curves. Missing wandb / no
    # login just disables logging, training is unaffected.
    if wandb is not None and wandb_project:
        try:
            # Auth via WANDB_API_KEY env / wandb login, never hardcoded.
            # Custom host (CoreWeave) via WANDB_BASE_URL env or config.
            base_url = os.environ.get('WANDB_BASE_URL') or config.get('wandb_base_url')
            wandb.init(project=wandb_project, entity=wandb_entity, name=wandb_run_name,
                       config=config, id=wandb_run_id,
                       resume='allow' if wandb_run_id else None,
                       settings=wandb.Settings(base_url=base_url) if base_url else None)
        except Exception as e:
            print(f'wandb disabled: {e}')
            wandb = None
    else:
        wandb = None

    loader.start()
    model.train()
    recent_loss = None  # detached tensor, materialized only at log interval
    recent_steps = 0
    next_ckpt_at = tokens_seen + checkpoint_tokens
    t_start, tokens_at_start = time.time(), tokens_seen
    optimizer.zero_grad(set_to_none=True)
    try:
        while tokens_seen < stop_tokens:
            lr_now = get_lr(tokens_seen)
            for group in optimizer.param_groups:
                group['lr'] = lr_now
            for micro in range(gradient_acc_steps):
                X, y = loader.get_batch('train', device)
                if device == 'cuda':
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits, full_aux_loss = model(X)
                else:
                    logits, full_aux_loss = model(X)
                loss = cross_entropy(logits, y)
                if full_aux_loss is not None:
                    loss = loss + aux_loss_weight * full_aux_loss  # aux loss averaged over MoE layers
                (loss / gradient_acc_steps).backward()
                recent_loss = loss.detach() if recent_loss is None else recent_loss + loss.detach()
                recent_steps += 1
                iter_num += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            tokens_seen += tokens_per_step

            if iter_num % log_interval < gradient_acc_steps and recent_steps:
                current_avg_loss = (recent_loss / recent_steps).item()
                recent_loss, recent_steps = None, 0
                tok_s = (tokens_seen - tokens_at_start) / (time.time() - t_start)
                print(f'Step {opt_step}, Iter {iter_num}, Tokens {tokens_seen/1e9:.3f}B, '
                      f'Avg Loss: {current_avg_loss:.4f}, LR: {lr_now:.3e}, {tok_s:,.0f} tok/s', flush=True)
                with open(os.path.join(model_dir, 'training_log.txt'), 'a') as f:
                    f.write(f'Step {opt_step}, Tokens {tokens_seen/1e9:.3f}B, Avg Loss: {current_avg_loss:.4f}, LR: {lr_now:.3e}\n')
                if wandb is not None:
                    wandb.log({'train/loss': current_avg_loss, 'lr': lr_now,
                               'tokens_seen': tokens_seen, 'opt_step': opt_step}, step=iter_num)

            if iter_num % eval_interval < gradient_acc_steps and loader.val_memmaps:
                @torch.no_grad()
                def estimate_loss(source):
                    model.eval()
                    losses = []
                    for _ in range(eval_iters):
                        X_v, Y_v = loader.get_batch('val', device, source)
                        if device == 'cuda':
                            with torch.autocast('cuda', dtype=torch.bfloat16):
                                l_out, a_l = model(X_v)
                        else:
                            l_out, a_l = model(X_v)
                        v_loss = cross_entropy(l_out, Y_v)
                        if a_l is not None:
                            v_loss = v_loss + aux_loss_weight * a_l
                        losses.append(v_loss)
                    model.train()
                    return torch.stack(losses).mean().item()

                # Per-source val loss; sources without val_*.bin are skipped.
                val_losses = {s: estimate_loss(s) for s in data_sources if s in loader.val_memmaps}
                val_str = ', '.join(f'{s}={v:.4f}' for s, v in val_losses.items())
                print(f'Val Loss @ {tokens_seen/1e9:.3f}B tokens: {val_str}', flush=True)
                if wandb is not None:
                    wandb.log({**{f'val/{s.lstrip("_")}': v for s, v in val_losses.items()},
                               'val/loss': sum(val_losses.values()) / len(val_losses),
                               'lr': lr_now, 'tokens_seen': tokens_seen}, step=iter_num)

            if tokens_seen >= next_ckpt_at:
                save_checkpoint(model, optimizer, loader, iter_num, opt_step, tokens_seen)
                next_ckpt_at = tokens_seen + checkpoint_tokens
    except KeyboardInterrupt:
        print('Interrupted, saving checkpoint...')
        save_checkpoint(model, optimizer, loader, iter_num, opt_step, tokens_seen)
        loader.close()
        if wandb is not None:
            wandb.finish()
        return
    save_checkpoint(model, optimizer, loader, iter_num, opt_step, tokens_seen)
    loader.close()
    if wandb is not None:
        wandb.finish()
    print(f'Training complete at {tokens_seen/1e9:.3f}B tokens.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='moe_config.json')
    parser.add_argument('--phase', choices=['bulk', 'extension'], default='bulk')  # bulk 4K, extension 16K
    parser.add_argument('--resume', default=None, help="checkpoint path or 'latest'")
    parser.add_argument('--resume-tokens', type=int, default=None)
    parser.add_argument('--total-tokens', type=int, default=None)
    parser.add_argument('--stop-tokens', type=int, default=None)
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--model-dir', default=None)
    parser.add_argument('--wandb-project', default=None)
    parser.add_argument('--wandb-entity', default=None)
    parser.add_argument('--wandb-run-name', default=None)
    parser.add_argument('--no-wandb', action='store_true')
    args = parser.parse_args()

    # Load configurations from moe_config.json
    with open(args.config, 'r') as f:
        config = json.load(f)
    if args.phase == 'extension':
        # 1 x 16384 x accum 4 = same 65536 tokens/step as bulk 2 x 4096 x 8
        config['block_size'], config['batch_size'], config['gradient_acc_steps'] = 16384, 1, 4
    if args.total_tokens is not None:
        config['total_tokens'] = args.total_tokens
    print(config)

    # model specific
    vocab_size = config.get("vocab_size", 50304)
    d_model = config.get("d_model", 768)
    num_heads = config.get("num_heads", 16)
    d_ff = config.get("d_ff", 2048)
    num_layers = config.get("num_layers", 16)
    num_experts = config.get("num_experts", 16)
    block_size = config.get("block_size", 4096)
    rope_theta = config.get("rope_theta", 50000)
    top_k = config.get("top_k", 2)
    dropout = config.get("dropout", 0.0)

    # training specific
    batch_size = config.get("batch_size", 2)
    gradient_acc_steps = config.get("gradient_acc_steps", 8)
    log_interval = config.get("log_interval", 100)
    eval_interval = config.get("eval_interval", 5000)
    eval_iters = config.get("eval_iters", 20)
    lr = config.get("lr", 4e-4)
    min_lr = config.get("min_lr", 4e-5)
    warmup_steps = config.get("warmup_steps", 900)
    total_tokens = config.get("total_tokens", 6_500_000_000)
    decay_tokens = config.get("decay_tokens", 1_000_000_000)
    checkpoint_tokens = config.get("checkpoint_tokens", 50_000_000)
    keep_checkpoints = config.get("keep_checkpoints", 2)
    aux_loss_weight = config.get("aux_loss_weight", 1e-2)
    grad_clip = config.get("grad_clip", 1.0)
    seed = config.get("seed", 1337)
    tokens_per_step = batch_size * block_size * gradient_acc_steps
    stop_tokens = args.stop_tokens if args.stop_tokens is not None else (
        total_tokens if args.phase == 'extension' else total_tokens - 500_000_000)

    data_dir = args.data_dir or config.get("data_dir", "./data")
    model_dir = args.model_dir or config.get("model_dir", "./checkpoints")
    wandb_project = None if args.no_wandb else (args.wandb_project or config.get("wandb_project", "pretrain"))
    wandb_entity = args.wandb_entity or config.get("wandb_entity", "bhargav-kulkarni00-qualcomm")
    wandb_run_name = args.wandb_run_name or config.get("wandb_run_name")
    os.makedirs(model_dir, exist_ok=True)
    data_sources = [s["suffix"] for s in config["data_sources"] if s["weight"] > 0]
    data_weights = [s["weight"] for s in config["data_sources"] if s["weight"] > 0]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = MoETransformer(vocab_size, d_model, num_heads, d_ff, num_layers, num_experts, max_seq_len=block_size, top_k=top_k, dropout=dropout, rope_theta=rope_theta)
    print(sum(p.numel() for p in model.parameters()))
    # Weight decay only on matrices (dim >= 2), not on norms/biases/router
    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": config.get("weight_decay", 0.01)},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=lr, betas=[config.get("beta1", 0.9), config.get("beta2", 0.95)])

    loader = AsyncMultiSourceDataLoader(
        data_dir=data_dir, block_size=block_size, batch_size=batch_size,
        data_sources=data_sources, data_weights=data_weights, seed=seed)

    resume_ckpt = args.resume
    if resume_ckpt == 'latest':
        ckpts = sorted(glob.glob(os.path.join(model_dir, 'ckpt_*.pt')), key=os.path.getmtime)
        if not ckpts:
            raise SystemExit(f'--resume latest: no ckpt_*.pt in {model_dir}')
        resume_ckpt = ckpts[-1]

    training_fn(model, optimizer, loader, stop_tokens, resume_ckpt, args.resume_tokens)
