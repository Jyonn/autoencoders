# Training

For field-by-field trainer parameter meanings, see [Configuration Reference](configuration-reference.md#trainer-configs).

## Unified YAML entrypoint

All example runs go through:

```bash
python examples/trainer.py --config <path-to-config.yaml>
```

Each config is split into:

- `dataset`
- `model`
- `encoder`
- `decoder`
- `trainer`

`dataset`, `model`, `encoder`, and `decoder` use `name + config` structure. `trainer` is a flat config block.

## Runtime placeholders

Example configs support runtime overrides such as:

```yaml
max_vectors: ${max_vectors:5000}$
epochs: ${epoch:5}$
learning_rate: ${lr:0.001}$
```

So you can run:

```bash
python examples/trainer.py --config examples/configs/glove/ae.yaml --epoch 10 --lr 0.0005
```

## Trainer optimization options

`TrainingConfig` now supports:

- `optimizer_name`: `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`
- `weight_decay`
- `lr_scheduler_type`: `none`, `constant`, `linear`, `cosine`
- `warmup_epochs`
- `grad_clip_norm`

Example:

```yaml
trainer:
  output_dir: artifacts/glove/ae
  epochs: ${epoch:5}$
  batch_size: 256
  learning_rate: ${lr:0.001}$
  optimizer_name: adamw
  weight_decay: ${wd:0.01}$
  lr_scheduler_type: cosine
  warmup_epochs: ${warmup:1}$
  grad_clip_norm: ${clip:1.0}$
  device: auto
  seed: 42
```

## Evaluate metric list

The trainer logs and `save_best_by` use short metric names:

- `loss`
- `recon`
- `sparse`
- `topk`
- `kl-sparse`
- `contract`
- `mmd`
- `adv`
- `disc`
- `commit`
- `book`
- `kl`
- `free-kl`
- `codes`
- `usage`
- `ppl`
- `dead`
- `coll`

`coll` is the collision rate for quantized models and is now shown by default.

## Display metric switches

Use `trainer.display_metrics` to hide specific metrics from terminal logs. Any omitted metric defaults to `true`.

```yaml
trainer:
  output_dir: artifacts/glove/rqvae
  epochs: ${epoch:5}$
  batch_size: 256
  learning_rate: ${lr:0.001}$
  display_metrics:
    commit: false
    book: false
    coll: true
  save_best_by: [loss, coll]
```

`display_metrics` and `save_best_by` both use the same short names listed above.

## Full-screen terminal dashboard

The trainer now supports a `Textual`-based full-screen terminal dashboard in addition to the default streaming CLI logger.

Use these trainer fields:

- `display_backend`: `cli` or `textual`
- `textual_refresh_hz`: refresh cadence for the live dashboard
- `textual_exit_delay`: how long the dashboard remains visible after training finishes before exiting

Example:

```yaml
trainer:
  output_dir: artifacts/mind/rqvae
  epochs: ${epoch:40}$
  batch_size: ${batch_size:5000}$
  learning_rate: ${lr:0.001}$
  display_backend: textual
  textual_refresh_hz: 6.0
  textual_exit_delay: 1.0
```

Notes:

- `textual` mode is intended for real interactive terminals.
- In non-TTY environments, such as redirected output or tests, it safely falls back to the standard CLI logger.
- The full-screen dashboard keeps the current run, recent evaluation frames, and per-metric best epochs on one page instead of overwriting a single terminal line.

## Family-specific trainers

- `AETrainer`
- `VAETrainer`
- `VQTrainer`
- `FactorVAETrainer`
- `AdversarialAutoencoderTrainer`

The unified entrypoint selects the correct trainer from `model.name`.
