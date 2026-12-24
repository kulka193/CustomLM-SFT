"""
train_moe.py - standalone pretraining script for CustomLM (MoE).

Replaces train_moe.ipynb. Single-process (one GPU, e.g. Colab A100);
no accelerate dependency. bf16 autocast on CUDA, fp32 on CPU.

Run (bulk phase, 4K context, stops at 6B tokens):
    python train_moe.py --config moe_config.json

Resume after a dead session (latest checkpoint in model_dir):
    python train_moe.py --config moe_config.json --resume latest

Extension phase (16K context, 6B -> 6.5B tokens, LR already decaying):
    python train_moe.py --config moe_config.json --phase extension --resume latest

Stretch to 7B total (deferrable because the schedule is WSD):
    python train_moe.py --config moe_config.json --total-tokens 7000000000 \
        --stop-tokens 6500000000 --resume latest
    # then extension with --total-tokens 7000000000 --stop-tokens 7000000000

Data: pretokenized uint16 .bin files in data_dir, named
train{suffix}.bin / val{suffix}.bin per source in moe_config.json
(e.g. train_fweb.bin). Sources are sampled PER SEQUENCE (not per
micro-batch) using the configured weights. Validation is per-source
for every val_*.bin that exists; missing val files are reported and
skipped, never silently substituted.

LR schedule: WSD (warmup-stable-decay) defined in OPTIMIZER steps /
tokens seen, fixing the notebook bug where the cosine horizon was in
micro-iters but scheduler.step() ran once per gradient-accumulation
cycle (LR only traversed 25% of the cosine). Peak 4e-4, warmup 900
optimizer steps from 10% of peak, stable, cosine decay over the last
decay_tokens (default 1B) to 10% of peak (4e-5). The schedule is a
pure function of tokens_seen, so resume and the 4K -> 16K phase
transition continue it exactly, and extending total_tokens during
the stable phase just extends the plateau.

Checkpoints: full resumable state (model, optimizer, schedule state,
RNG, iter/tokens) written atomically every checkpoint_tokens
(default 50M), keeping the latest keep_checkpoints (default 2).
Old weights-only checkpoints still load (optimizer/schedule start
fresh; pass --resume-tokens to set the schedule position).
"""

import argparse
import glob
import json
import math
import os
import pickle
import queue
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from model_moe import MoETransformer


# ----------------------------------------------------------------------
# LR schedule (pure function of tokens seen; unit-testable without torch
# training loop)
# ----------------------------------------------------------------------

def wsd_lr(tokens_seen, peak_lr, min_lr, warmup_steps, tokens_per_step,
           total_tokens, decay_tokens):
    """WSD learning rate at a given point in training.

    Warmup: linear from 10% of peak to peak over warmup_steps
    optimizer steps. Stable: peak until (total_tokens - decay_tokens).
    Decay: cosine from peak to min_lr over the last decay_tokens.
    """
    warmup_tokens = warmup_steps * tokens_per_step
    if tokens_seen < warmup_tokens:
        frac = tokens_seen / max(1, warmup_tokens)
        return peak_lr * (0.1 + 0.9 * frac)
    decay_start = total_tokens - decay_tokens
    if tokens_seen < decay_start:
        return peak_lr
    if tokens_seen >= total_tokens:
        return min_lr
    frac = (tokens_seen - decay_start) / max(1, decay_tokens)
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    return min_lr + (peak_lr - min_lr) * cosine


# ----------------------------------------------------------------------
# Data loader: per-sequence source sampling, async prefetch
# ----------------------------------------------------------------------

class AsyncMultiSourceDataLoader:
    """Prefetching loader over pretokenized uint16 .bin sources.

    Each SEQUENCE in a micro-batch draws its own source from the mix
    weights, so a micro-gradient is never single-domain (the notebook
    sampled one source per micro-batch).
    """

    def __init__(self, data_dir, block_size, batch_size, sources,
                 queue_size=10, pin_memory=False, seed=1337):
        # sources: list of {"name": str, "suffix": str, "weight": float}
        self.data_dir = data_dir
        self.block_size = block_size
        self.batch_size = batch_size
        self.pin_memory = pin_memory
        self.rng = random.Random(seed)

        self.sources = []
        self.train_memmaps = {}
        self.val_memmaps = {}
        for src in sources:
            suffix = src["suffix"]
            train_path = os.path.join(data_dir, f"train{suffix}.bin")
            if not os.path.exists(train_path):
                raise FileNotFoundError(
                    f"training data for source '{src['name']}' not found: "
                    f"{train_path} (check data_dir / suffix in config, "
                    f"or remove the source / set its weight to 0)")
            self.train_memmaps[suffix] = np.memmap(
                train_path, dtype=np.uint16, mode="r")
            val_path = os.path.join(data_dir, f"val{suffix}.bin")
            if os.path.exists(val_path):
                self.val_memmaps[suffix] = np.memmap(
                    val_path, dtype=np.uint16, mode="r")
            self.sources.append(src)

        total_weight = sum(s["weight"] for s in self.sources)
        self.weights = [s["weight"] / total_weight for s in self.sources]
        self.suffixes = [s["suffix"] for s in self.sources]

        for src in self.sources:
            n = len(self.train_memmaps[src["suffix"]])
            has_val = src["suffix"] in self.val_memmaps
            print(f"  source {src['name']:>16}  train{suffix_of(src)}.bin  "
                  f"{n/1e9:.3f}B tokens  weight {src['weight']:.2f}  "
                  f"val: {'yes' if has_val else 'MISSING'}")

        self.train_queue = queue.Queue(maxsize=queue_size)
        self.running = True
        self.train_thread = threading.Thread(
            target=self._producer, daemon=True)
        self.train_thread.start()

    def _sample_batch(self, memmaps, suffixes, weights):
        xs, ys = [], []
        for _ in range(self.batch_size):
            suffix = self.rng.choices(suffixes, weights=weights, k=1)[0]
            data = memmaps[suffix]
            i = self.rng.randrange(len(data) - self.block_size)
            xs.append(torch.from_numpy(
                data[i:i + self.block_size].astype(np.int64)))
            ys.append(torch.from_numpy(
                data[i + 1:i + 1 + self.block_size].astype(np.int64)))
        x, y = torch.stack(xs), torch.stack(ys)
        if self.pin_memory:
            x, y = x.pin_memory(), y.pin_memory()
        return x, y

    def _producer(self):
        while self.running:
            batch = self._sample_batch(
                self.train_memmaps, self.suffixes, self.weights)
            self.train_queue.put(batch)

    def get_batch(self, device):
        x, y = self.train_queue.get()
        return (x.to(device, non_blocking=True),
                y.to(device, non_blocking=True))

    def get_val_batch(self, suffix, device):
        # Validation batches are drawn synchronously, per source.
        x, y = self._sample_batch(
            {suffix: self.val_memmaps[suffix]}, [suffix], [1.0])
        return (x.to(device, non_blocking=True),
                y.to(device, non_blocking=True))

    def close(self):
        self.running = False
        while not self.train_queue.empty():
            try:
                self.train_queue.get_nowait()
            except queue.Empty:
                break


def suffix_of(src):
    return src["suffix"]


# ----------------------------------------------------------------------
# Checkpoint helpers
# ----------------------------------------------------------------------

def rng_state_dict():
    return {
        "python": torch.ByteTensor(list(pickle.dumps(random.getstate()))),
        "numpy": torch.ByteTensor(list(pickle.dumps(np.random.get_state()))),
        "torch": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else []),
    }


def restore_rng(state):
    if not state:
        return
    random.setstate(pickle.loads(bytes(state["python"].tolist())))
    np.random.set_state(pickle.loads(bytes(state["numpy"].tolist())))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(path, model, optimizer, iter_num, opt_step,
                    tokens_seen, config):
    ckpt_state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        # Schedule is a pure function of tokens_seen; store its inputs
        # so a resume can verify it is continuing the same schedule.
        "scheduler": {
            "tokens_seen": tokens_seen,
            "opt_step": opt_step,
            "total_tokens": config["total_tokens"],
            "decay_tokens": config["decay_tokens"],
            "warmup_steps": config["warmup_steps"],
            "peak_lr": config["lr"],
            "min_lr": config["min_lr"],
        },
        "iter_num": iter_num,
        "opt_step": opt_step,
        "tokens_seen": tokens_seen,
        "config": config,
        "rng_state": rng_state_dict(),
    }
    tmp_path = path + ".tmp"
    torch.save(ckpt_state, tmp_path)
    os.replace(tmp_path, path)  # atomic


def prune_checkpoints(model_dir, keep):
    ckpts = sorted(glob.glob(os.path.join(model_dir, "ckpt_*.pt")),
                   key=os.path.getmtime)
    for old in ckpts[:-keep] if keep > 0 else []:
        os.remove(old)


def latest_checkpoint(model_dir):
    ckpts = sorted(glob.glob(os.path.join(model_dir, "ckpt_*.pt")),
                   key=os.path.getmtime)
    return ckpts[-1] if ckpts else None


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="CustomLM MoE pretraining")
    p.add_argument("--config", default="moe_config.json")
    p.add_argument("--phase", choices=["bulk", "extension"], default="bulk",
                   help="bulk: 4K ctx, batch 4; extension: 16K ctx, batch 1")
    p.add_argument("--resume", default=None,
                   help="checkpoint path, or 'latest' for newest in model_dir")
    p.add_argument("--resume-tokens", type=int, default=None,
                   help="tokens already seen (for old weights-only ckpts)")
    p.add_argument("--total-tokens", type=int, default=None,
                   help="override total token budget (schedule horizon)")
    p.add_argument("--stop-tokens", type=int, default=None,
                   help="stop this invocation at this many cumulative tokens")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--lr", type=float, default=None, help="peak LR override")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        config = json.load(f)

    # Phase presets; explicit CLI overrides win over both.
    if args.phase == "extension":
        config["block_size"] = 16384
        config["batch_size"] = 1
    if args.total_tokens is not None:
        config["total_tokens"] = args.total_tokens
    if args.stop_tokens is None:
        if args.phase == "extension":
            args.stop_tokens = config["total_tokens"]
        else:
            # Bulk stops where extension begins: total - 0.5B.
            args.stop_tokens = config["total_tokens"] - 500_000_000
    if args.block_size is not None:
        config["block_size"] = args.block_size
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
    if args.model_dir is not None:
        config["model_dir"] = args.model_dir
    if args.lr is not None:
        config["lr"] = args.lr
    if args.seed is not None:
        config["seed"] = args.seed

    seed = config.get("seed", 1337)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    block_size = config["block_size"]
    batch_size = config["batch_size"]
    grad_accum = config["gradient_acc_steps"]
    tokens_per_step = batch_size * block_size * grad_accum
    print(f"phase={args.phase} device={device} block_size={block_size} "
          f"batch={batch_size} accum={grad_accum} "
          f"tokens/optimizer-step={tokens_per_step}")
    print(f"total_tokens={config['total_tokens']/1e9:.2f}B "
          f"stop_tokens={args.stop_tokens/1e9:.2f}B "
          f"peak_lr={config['lr']} min_lr={config['min_lr']} "
          f"warmup_steps={config['warmup_steps']} "
          f"decay_tokens={config['decay_tokens']/1e9:.2f}B "
          f"dropout={config['dropout']}")

    sources = [s for s in config["data_sources"] if s["weight"] > 0]
    print("data sources:")
    loader = AsyncMultiSourceDataLoader(
        data_dir=config["data_dir"], block_size=block_size,
        batch_size=batch_size, sources=sources,
        pin_memory=(device == "cuda"), seed=seed)
    missing_val = [s["name"] for s in sources
                   if s["suffix"] not in loader.val_memmaps]
    if missing_val:
        print(f"WARNING: no val_*.bin for {missing_val}; validation will "
              f"cover only {[s['name'] for s in sources if s['suffix'] in loader.val_memmaps]}")

    model = MoETransformer(
        config["vocab_size"], config["d_model"], config["num_heads"],
        config["d_ff"], config["num_layers"], config["num_experts"],
        max_seq_len=block_size, top_k=config.get("top_k", 2),
        dropout=config["dropout"], rope_theta=config.get("rope_theta", 50000))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params/1e6:.1f}M total")

    # Weight decay only on matrices (dim >= 2), not on norms/biases/router
    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    no_decay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": config["weight_decay"]},
         {"params": no_decay_params, "weight_decay": 0.0}],
        lr=config["lr"], betas=(config["beta1"], config["beta2"]))
    criterion = torch.nn.CrossEntropyLoss()
    aux_weight = config.get("aux_loss_weight", 1e-2)

    os.makedirs(config["model_dir"], exist_ok=True)
    iter_num = 0        # micro-batches
    opt_step = 0        # optimizer steps
    tokens_seen = 0

    resume_path = args.resume
    if resume_path == "latest":
        resume_path = latest_checkpoint(config["model_dir"])
        if resume_path is None:
            raise SystemExit(f"--resume latest: no ckpt_*.pt in "
                             f"{config['model_dir']}")
    if resume_path:
        loaded = torch.load(resume_path, weights_only=True,
                            map_location="cpu")
        if isinstance(loaded, dict) and "model" in loaded:
            model.load_state_dict(loaded["model"])
            optimizer.load_state_dict(loaded["optimizer"])
            iter_num = loaded.get("iter_num", 0)
            opt_step = loaded.get("opt_step", 0)
            tokens_seen = loaded.get("tokens_seen", 0)
            restore_rng(loaded.get("rng_state"))
            print(f"resumed full checkpoint {resume_path} at "
                  f"tokens_seen={tokens_seen/1e9:.3f}B opt_step={opt_step}")
        else:
            # Old weights-only checkpoint: optimizer/schedule start fresh.
            model.load_state_dict(loaded)
            tokens_seen = args.resume_tokens or 0
            opt_step = tokens_seen // tokens_per_step
            print(f"loaded weights-only checkpoint {resume_path}; "
                  f"optimizer fresh, tokens_seen set to {tokens_seen} "
                  f"(use --resume-tokens to change)")
    if args.resume_tokens is not None and resume_path:
        tokens_seen = args.resume_tokens
        opt_step = tokens_seen // tokens_per_step

    def current_lr():
        return wsd_lr(tokens_seen, config["lr"], config["min_lr"],
                      config["warmup_steps"], tokens_per_step,
                      config["total_tokens"], config["decay_tokens"])

    log_interval = config["log_interval"]            # micro-batches
    eval_interval = config.get("eval_interval", 5000)  # micro-batches
    eval_iters = config.get("eval_iters", 20)
    checkpoint_tokens = config.get("checkpoint_tokens", 50_000_000)
    keep_checkpoints = config.get("keep_checkpoints", 2)
    next_checkpoint_at = tokens_seen + checkpoint_tokens

    model.train()
    recent_loss = None   # detached tensor, materialized only at log time
    recent_steps = 0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.time()
    tokens_at_start = tokens_seen

    try:
        while tokens_seen < args.stop_tokens:
            # LR is set from tokens_seen before the optimizer step, so
            # warmup/stable/decay are exact across resume and phases.
            lr_now = current_lr()
            for group in optimizer.param_groups:
                group["lr"] = lr_now

            for micro in range(grad_accum):
                X, y = loader.get_batch(device)
                if device == "cuda":
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits, aux_loss = model(X)
                        loss = criterion(logits.view(-1, logits.size(-1)),
                                         y.view(-1))
                else:
                    logits, aux_loss = model(X)
                    loss = criterion(logits.view(-1, logits.size(-1)),
                                     y.view(-1))
                if aux_loss is not None:
                    # aux loss is averaged over MoE layers in model_moe.py
                    loss = loss + aux_weight * aux_loss
                (loss / grad_accum).backward()
                recent_loss = (loss.detach() if recent_loss is None
                               else recent_loss + loss.detach())
                recent_steps += 1
                iter_num += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           config.get("grad_clip", 1.0))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            tokens_seen += tokens_per_step

            if iter_num % log_interval < grad_accum and recent_steps:
                avg_loss = (recent_loss / recent_steps).item()
                recent_loss, recent_steps = None, 0
                elapsed = time.time() - t_start
                tok_s = (tokens_seen - tokens_at_start) / max(elapsed, 1e-9)
                msg = (f"step {opt_step} iter {iter_num} "
                       f"tokens {tokens_seen/1e9:.3f}B "
                       f"loss {avg_loss:.4f} lr {lr_now:.3e} "
                       f"{tok_s:,.0f} tok/s")
                print(msg, flush=True)
                with open(os.path.join(config["model_dir"],
                                       "training_log.txt"), "a") as f:
                    f.write(msg + "\n")

            if iter_num % eval_interval < grad_accum and loader.val_memmaps:
                model.eval()
                val_msgs = []
                with torch.no_grad():
                    for src in sources:
                        suffix = src["suffix"]
                        if suffix not in loader.val_memmaps:
                            continue
                        losses = []
                        for _ in range(eval_iters):
                            X_v, y_v = loader.get_val_batch(suffix, device)
                            if device == "cuda":
                                with torch.autocast("cuda",
                                                    dtype=torch.bfloat16):
                                    logits, aux_loss = model(X_v)
                            else:
                                logits, aux_loss = model(X_v)
                            v_loss = criterion(
                                logits.view(-1, logits.size(-1)),
                                y_v.view(-1))
                            if aux_loss is not None:
                                v_loss = v_loss + aux_weight * aux_loss
                            losses.append(v_loss)
                        mean_v = torch.stack(losses).mean().item()
                        val_msgs.append(f"{src['name']}={mean_v:.4f}")
                print(f"  val @ {tokens_seen/1e9:.3f}B tokens: "
                      + "  ".join(val_msgs), flush=True)
                model.train()

            if tokens_seen >= next_checkpoint_at:
                save_path = os.path.join(
                    config["model_dir"], f"ckpt_{tokens_seen}.pt")
                save_checkpoint(save_path, model, optimizer, iter_num,
                                opt_step, tokens_seen, config)
                prune_checkpoints(config["model_dir"], keep_checkpoints)
                print(f"  checkpoint saved: {save_path}", flush=True)
                next_checkpoint_at = tokens_seen + checkpoint_tokens
    except KeyboardInterrupt:
        print("interrupted; saving checkpoint before exit...")
        save_path = os.path.join(config["model_dir"],
                                 f"ckpt_{tokens_seen}.pt")
        save_checkpoint(save_path, model, optimizer, iter_num, opt_step,
                        tokens_seen, config)
        prune_checkpoints(config["model_dir"], keep_checkpoints)
        print(f"  checkpoint saved: {save_path}")
        loader.close()
        return

    # Final checkpoint at phase end.
    save_path = os.path.join(config["model_dir"], f"ckpt_{tokens_seen}.pt")
    save_checkpoint(save_path, model, optimizer, iter_num, opt_step,
                    tokens_seen, config)
    prune_checkpoints(config["model_dir"], keep_checkpoints)
    print(f"done: tokens_seen={tokens_seen/1e9:.3f}B "
          f"final checkpoint {save_path}")
    loader.close()


if __name__ == "__main__":
    main()
