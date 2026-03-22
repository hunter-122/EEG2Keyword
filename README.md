# Multimodal EEG-Video-Text Keyword Retrieval (Aligned InfoNCE)

This repository contains experiments for multimodal keyword prediction/retrieval from:
- EEG signals (`EEG_processed/`)
- Video frame embeddings (`preExtractedFrames/`)
- Transcript text (`TEXT/`)

The latest pipeline is implemented in `BERTTopic.ipynb`.

## Problem Context

Earlier versions used a hybrid objective:
- `lambda * BCE + (1 - lambda) * InfoNCE`
- sampled hard negatives
- partially mismatched train/eval embedding paths

That setup produced very low retrieval quality (Top-10 near 1%).

## Major Updates Implemented

The notebook now includes a full aligned contrastive pipeline with the following key fixes.

### 1) Loss Alignment: Full-Vocabulary Multi-Positive InfoNCE

Updated to an aligned multi-positive InfoNCE objective over the full keyword vocabulary:
- No BCE term
- No sampled hard negatives in the final aligned section
- All positives for each sample are used
- Denominator uses full vocabulary similarities

Implementation section:
- `AlignedMultiPositiveInfoNCE`
- "Aligned InfoNCE Pipeline (No BCE, No Negative Sampling)"

### 2) Shared Embedding Space for Train and Retrieval

The final section ensures:
- Query path and keyword path share the same projection space
- FAISS index is built from the same encoded keyword vectors used by the loss
- Evaluation is done in the same embedding space used during training

This removes train/eval representation mismatch.

### 3) Temperature and Logit-Scale Stabilization

The aligned loss uses trainable logit scaling with stability controls:
- initialized from `init_temperature`
- bounded scale in forward pass for numerical stability

### 4) Text/Keyword Canonicalization

Keyword normalization is consistently applied:
- strip + lowercase
- ignore `nan` placeholders

This avoids silent keyword-to-vocabulary mismatches.

### 5) AMP + Gradient Safety

Training uses mixed precision safely:
- `scaler.scale(loss).backward()`
- `scaler.unscale_(optimizer)` before gradient clipping
- `clip_grad_norm_` after unscale

This avoids incorrect clipping behavior under AMP.

### 6) Subject-Wise Splitting and Aligned Dataloading

Dataset split strategy:
- per-subject split
- `70% train / 10% val / 20% test`

The same split logic is used consistently for training/validation/testing.

## Latest Observed Results

### Prior Hybrid/BCE-InfoNCE Stage (older run)
- Top-1: `0.0012`
- Top-5: `0.0083`
- Top-10: `0.0179`
- Recall@10: `0.0018`

### Latest Aligned InfoNCE Stage (current run)
- Top-1 Accuracy: `0.0536`
- Top-5 Accuracy: `0.2321`
- Top-10 Accuracy: `0.3738`
- Recall@10: `0.0454`
- Mean positive similarity: `0.2213`
- Mean hardest-negative similarity: `0.3879`
- Gap (pos - hard-neg): `-0.1666`

## Interpretation of Current Metrics

The aligned pipeline significantly improved retrieval quality (especially Top-10), but the similarity diagnostics indicate remaining ranking miscalibration:
- hard negatives are still more similar than positives on average
- retrieval improved, but embedding separation is still incomplete

So this is a strong step forward, but not yet fully converged representation quality.

## Notebook to Run

Main notebook:
- `BERTTopic.ipynb`

The final aligned section starts around:
- "## AGENT ASSISTANCE STARTS"
- "## Aligned InfoNCE Pipeline (No BCE, No Negative Sampling)"

## Main Artifacts

- `best_hyperparameters.json` (previous Optuna/hybrid stage)
- `best_model.pt` (previous stage checkpoint)
- `best_model_aligned_infonce.pt` (aligned InfoNCE checkpoint)

## Repro Notes

1. Ensure CUDA-enabled PyTorch environment is active.
2. Confirm all three data folders are present with matching subject/trial alignment:
   - `EEG_processed/`
   - `preExtractedFrames/`
   - `TEXT/`
3. Run `BERTTopic.ipynb` in order.
4. Use the aligned InfoNCE section for final train/eval numbers.

## Known Operational Issues Seen During Experiments

- Interrupted Optuna runs can leave DataLoader pin-memory worker tracebacks after `KeyboardInterrupt`; this is not necessarily a data corruption issue.
- Very long hyperparameter sweeps are expensive for this dataset scale.

## Next Practical Improvements

- Add checkpointed early stopping around aligned Top-10/Recall@10 (not only val loss).
- Add keyword frequency floor or vocabulary pruning experiments for robustness.
- Add a small fixed validation retrieval set for faster iteration before full test pass.
