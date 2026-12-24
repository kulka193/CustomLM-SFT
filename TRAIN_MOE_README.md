# train_moe.py — how to run

Standalone pretraining script replacing `train_moe.ipynb`. Single GPU
(Colab A100), bf16 autocast, no accelerate dependency.

## Data layout expected

Pretokenized uint16 files in `data_dir` (default `./data`), named
`train{suffix}.bin` / `val{suffix}.bin` per source in `moe_config.json`:

| source | file | weight |
|---|---|---|
| fineweb_edu | train_fweb.bin | 0.55 |
| cosmopedia_v2 | train_cosmo.bin | 0.10 |
| python_edu | train_pyedu.bin | 0.10 |
| finemath4 | train_fmath4.bin | 0.08 |
| general_web | train_web.bin | 0.07 |
| wiki_stack_books | train_rpj.bin | 0.05 |
| ultratextbooks2 | train_utb2.bin | 0.05 |

The script prints each source's token count at startup and errors out
listing any missing `train_*.bin`. Missing `val_*.bin` files are
reported and skipped in validation (never silently substituted).
Set a source's weight to 0 to exclude it. Rename suffixes in the
config to match your actual files — `_cosmo`, `_pyedu`, `_web`, `_rpj`
are new names that need prep scripts / files created.

## Commands (Colab)

```bash
# bulk phase: 4K context, batch 4 x accum 4 = 65,536 tokens/step,
# stops at 6B tokens
python train_moe.py --config moe_config.json

# resume after a dead session (newest checkpoint in ./checkpoints)
python train_moe.py --config moe_config.json --resume latest

# extension phase: 16K context, batch 1 x accum 4, 6B -> 6.5B tokens,
# LR continues decaying (no warmup restart)
python train_moe.py --config moe_config.json --phase extension --resume latest
```

Stretch to 7B total (decide during the stable phase; WSD makes this
free): run bulk with `--total-tokens 7000000000 --stop-tokens 6500000000`,
then extension with `--total-tokens 7000000000`.

## Schedule / checkpointing defaults

- WSD LR in optimizer steps: peak 4e-4, warmup 900 steps from 4e-5,
  stable to 5.5B tokens, cosine decay over last 1B to 4e-5.
- Dropout 0.0. Aux loss weight 1e-2 (averaged over MoE layers).
  Weight decay 0.01 on matrices only. AdamW betas 0.9/0.95, clip 1.0.
- Log every 100 micro-batches; per-source validation every 5,000
  micros (20 batches/source); full resumable checkpoint every 50M
  tokens, latest 2 kept, atomic write. Ctrl-C also saves a checkpoint.
- Old weights-only checkpoints load with `--resume <path>
  --resume-tokens <tokens already seen>`.

## Config changes vs the pushed branch

Removed: `max_iters`, `resume_training`, `load_ckpt`, `ckpt_num`
(replaced by token budgets + `--resume`). Changed: `block_size`
16384 -> 4096 and `batch_size` 1 -> 4 (bulk defaults; extension via
`--phase`), `lr` 1e-4 -> 4e-4, `log_interval` 25000 -> 100,
`eval_iters` 100 -> 20 (now per source). Added: `top_k`, `dropout`,
`min_lr`, `warmup_steps`, `total_tokens`, `decay_tokens`,
`weight_decay`, `beta1`, `beta2`, `grad_clip`, `aux_loss_weight`,
`eval_interval`, `checkpoint_tokens`, `keep_checkpoints`, `seed`,
`data_dir`, `model_dir`, `data_sources`.
