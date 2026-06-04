# Changelog

## 0.6.8 - 2026-06-04

- Added the sibling `autoindexers` package to the published distribution so embedding-table indexers can be installed and imported alongside `autoencoders`.
- Added built-in classical indexers for `LSH`, `SimHash`, `PCA Hashing`, and `ITQ`, all sharing a full-table `build/query/save_pretrained/from_pretrained` interface over `TensorSpec(shape=(dim,))` embeddings.
- Added documentation for `autoindexers`, including README examples and a dedicated MkDocs `Indexers` page describing the new hashing backends and their configuration surface.

## 0.6.7 - 2026-06-03

- Fixed learned-codebook EMA maintenance hooks to run under `torch.no_grad()` across `VQVAE`, `PQVAE`, `RQVAE`, `VQVAE2`, and `OPQVAE`.
- Fixed `OPQVAE` EMA updates so the rotation path no longer rebuilds autograd graphs during codebook-maintenance steps, reducing the risk of cross-epoch CUDA memory retention.

## 0.6.6 - 2026-06-03

- Expanded optional trainer memory diagnostics with `pre-train`, `post-best-save`, and `post-gc` CUDA snapshots to help isolate cross-epoch GPU retention and checkpoint-save side effects.
- Added an explicit trainer-side runtime garbage-collection step for diagnostic runs so memory snapshots can distinguish live tensor retention from allocator cache behavior.

## 0.6.5 - 2026-06-03

- Added optional trainer memory diagnostics via `trainer.log_memory`, including per-epoch post-train, post-validation, and post-test device memory snapshots for CUDA and best-effort MPS runs.
- Added a quantizer setup summary line for `VQTrainer` runs so codebook size, assignment strategy, EMA, dead-code reset, k-means, and slot count are visible at startup.

## 0.6.4 - 2026-06-02

- Added `OPQVAE` as an orthogonally rotated product-quantized autoencoder family with tests and a `glove` example config.
- Documented `OPQVAE` in the MkDocs quantized-model tree and configuration reference.
- Fixed Sinkhorn assignment to run stably on Apple `mps` devices by using device-aware working dtypes and numerically stabilized normalization.

## 0.6.3 - 2026-05-20

- Removed the `Textual` training dashboard and returned the trainer to the classic CLI-only logging path.
- Dropped the standalone dashboard demo, `textual` optional dependency wiring, and the related MkDocs configuration/training documentation.

## 0.6.2 - 2026-05-20

- Fixed the `Textual` training dashboard layout so the top hero row no longer expands to fill the screen and hide the lower progress, health, history, and best-metric panels.
- Gave the live dashboard explicit row sizing and full-height panel behavior so the full-screen TUI remains visible and usable across real terminal environments.

## 0.6.1 - 2026-05-20

- Fixed the `Textual` training dashboard backend so it no longer starts the UI in a worker thread on Linux.
- Moved the live terminal dashboard to a subprocess-backed architecture, with the trainer publishing JSON state snapshots and the `Textual` app polling them safely from a process main thread.
- Preserved the full-screen TUI experience while keeping the existing non-TTY fallback and trainer integration semantics unchanged.

## 0.6.0 - 2026-05-20

- Added an optional full-screen `Textual` training dashboard backend, including live run metadata, progress, quantizer health, recent evaluation frames, and a per-metric best ledger.
- Added `trainer.display_backend`, `trainer.textual_refresh_hz`, and `trainer.textual_exit_delay` so YAML-driven runs can choose between the classic CLI logger and the new terminal UI.
- Added a standalone dashboard demo launcher and updated MkDocs training/configuration documentation for the new terminal display mode.
- Refreshed the browser showcase page for training-log layout exploration and kept the terminal UI feature guarded by a safe non-TTY fallback.

## 0.5.2 - 2026-05-19

- Consolidated best-epoch logging so each epoch prints at most one `BEST` line, even when multiple tracked validation metrics improve together.
- Made `BEST` summaries keep a fixed metric display order instead of reordering metrics around the winning target.
- Normalized best-metric tags to a fixed-width five-character format such as `<loss >`, `<coll >`, or `<multi>`.

## 0.5.1 - 2026-05-19

- Refined trainer best-epoch display so the `BEST` label and the winning metric tag are visually separated, with labels such as `BEST <loss>` and `BEST <commit>`.
- Changed trainer patience semantics so early-stopping patience resets whenever any configured `save_best_by` metric improves, instead of only when validation loss improves.

## 0.5.0 - 2026-05-19

- Improved trainer best-checkpoint selection by normalizing `save_best_by: codes` to `usage`, applying correct maximize/minimize directions for displayed short-name metrics, and allowing multiple best checkpoints to be tracked consistently by those short names.
- Updated best-evaluation logging so any epoch that improves one of the configured `save_best_by` metrics is printed immediately with a `BEST <metric>` label, such as `BEST loss` or `BEST coll`.
- Tightened quantized-model training behavior by adding full-evaluation collision-rate reporting, shared full-dataset split support, restored optional `RQVAE` EMA toggles, and an explicit configuration error when `sinkhorn` and `dead_code_reset` are enabled together.
- Expanded configuration and YAML documentation around evaluation metrics, display toggles, and best-checkpoint selection semantics.

## 0.4.3 - 2026-05-19

- Display `collision_rate` by default in quantized trainer evaluation logs under the short name `coll`.
- Added fine-grained `trainer.display_metrics` toggles so YAML configs can hide or show individual evaluation metrics by short name.
- Aligned `save_best_by` with the same displayed metric short names used in logs, without fallback aliases.
- Documented the full evaluation metric short-name list in MkDocs and annotated every example YAML with the available evaluation metrics and display-toggle usage.

## 0.4.2 - 2026-05-19

- Added support for evaluating vector-quantized models on full shared splits, so `train`, `validation`, and `test` can all point at the full dataset when desired.
- Added full-evaluation `collision_rate` reporting for learned-codebook quantized families such as `VQVAE`, `PQVAE`, and `RQVAE`.
- Restored optional `use_ema_codebook` support for `RQVAE` while preserving the corrected residual-quantizer update path.
- Disallowed `assignment_strategy='sinkhorn'` together with `dead_code_reset`, because the two mechanisms compete over code usage and can destabilize commitment losses.
- Added `save_best_by` to the trainer so runs can save multiple best checkpoints by validation metric short name, such as `loss`, `commit`, or `collision_rate`.

## 0.4.1 - 2026-05-19

- Added a dedicated MkDocs configuration reference page that explains the meaning of dataset, model, backbone, and trainer parameters used by the unified YAML entrypoint.
- Linked the dataset, backbone, training, and model overview pages back to the parameter reference so configuration fields are easier to discover.
- Fixed the `RQVAE` EMA residual-codebook update path so later residual quantizers continue to use the same forward-pass residual chain that produced the recorded indices.

## 0.4.0 - 2026-05-18

- Added trainer-side optimization features inspired by `RQ-VAE`, including `AdamW`, weight decay, schedulers, warmup, and gradient clipping through YAML-configurable training settings.
- Extended `MLPModule` with dropout, optional normalization (`layernorm` and `batchnorm`), and configurable Xavier initialization for stronger embedding autoencoder experiments.
- Added k-means codebook initialization for learned vector-codebook quantizers across `VQVAE`, `PQVAE`, `RQVAE`, `GumbelVQ`, and `VQVAE2`.
- Added Sinkhorn assignment as a learned-codebook quantization strategy, including per-codebook epsilon lists with `0.0` slots falling back to nearest-neighbor assignment.
- Expanded model documentation and MkDocs coverage for backbone, training, and quantized-model configuration trees.
- Refreshed stronger example YAMLs for `glove` experiments to exercise the new MLP regularization and quantizer assignment features.

## 0.3.0 - 2026-05-18

- Added `VisionTransformerModule` for image-to-sequence latent backbones on `H x W x C` image specs.
- Tightened auto-inferred decoder semantics: `decoder=None` is now allowed only when the model decoder input spec matches the encoder output spec.
- Aligned AE-, VAE-, and quantized-model core-space flows around explicit `sample_spec`, `encoder_output_spec`, and `core_spec` transitions.
- Added and refreshed release-ready YAML configs for `glove` and `cifar10` experiments, including CNN, ViT, and quantized image runs.
- Improved trainer-side config printing and pipeline shape tracing for YAML-driven experiments.
- Hardened CIFAR-10 downloading and quantized trainer compatibility for `RFSQ`, `VampPriorVAE`, `GumbelVQ`, and `VQVAE2`.

## 0.2.0 - 2026-05-18

- Unified training under one YAML-first entrypoint at `examples/trainer.py`.
- Added `DataSpec`-driven backbone construction and shape tracing.
- Added built-in `CNNModule` and `CIFAR10Dataset`.
- Aligned AE, VAE, and quantized families around shared core-space projection semantics.
- Added release-ready example configs for `glove` and `cifar10` experiments.
