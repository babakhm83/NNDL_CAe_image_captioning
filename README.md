# Image Captioning using Attention-based Encoder-Decoder

An encoder–decoder image captioning system for Persian (Farsi) captions, built on a frozen CNN encoder and an attention-based LSTM decoder implemented from scratch, with two extensions — scheduled sampling and scaled dot-product attention — evaluated against the baseline.

**Institution:** University of Tehran, School of Electrical and Computer Engineering
**Course:** Neural Networks and Deep Learning
**Author:** Babak Hosseini Mohtasham
**Full report:** [`CAe_Q2_report.pdf`](./CAe_Q2_report.pdf)
**Assignment specification:** [`NNDL_HWe.pdf`](./NNDL_HWe.pdf)
**Reference papers:** [`1502.03044v3.pdf`](./1502.03044v3.pdf) *(Show, Attend and Tell)*, [`1506.03099v3.pdf`](./1506.03099v3.pdf) *(Scheduled Sampling)*

---

## Overview

The project implements the "Show, Attend and Tell" architecture for image captioning — a CNN feature extractor paired with an attention-based LSTM decoder that learns to focus on different regions of the image as it generates each word — applied to a Persian-language captioning dataset. Beyond reproducing the base architecture, the project investigates two known extensions to the standard training and attention setup, and compares all three variants on held-out test data.

**Objectives:**

1. Build an image captioning pipeline for Persian text, including tokenization, dataset preparation, and a from-scratch attention-based LSTM decoder.
2. Train and evaluate a baseline encoder–decoder model with additive (Bahdanau-style) attention, using greedy and beam-search decoding.
3. Implement scheduled sampling — gradually replacing ground-truth tokens with the model's own predictions during training — to reduce the mismatch between training and inference conditions, and evaluate its effect on caption quality.
4. Replace the additive attention mechanism with scaled dot-product attention and evaluate whether it changes captioning performance.
5. Visualize attention maps to inspect which image regions the decoder attends to while generating each word.

## Methodology

| Component | Description |
|---|---|
| **Dataset** | `coco-flickr-fa-40k` — a Persian-captioned image dataset; Persian text is normalized and tokenized with `hazm`, with a custom tokenizer built over the training vocabulary |
| **Encoder** | EfficientNet-B4 (ImageNet-pretrained, frozen), used as a spatial feature extractor rather than a classifier — its final feature map is flattened into a sequence of region embeddings |
| **Decoder** | A custom LSTM implemented from its constituent gates (rather than `nn.LSTM`), combined with an attention module that computes a context vector over encoder feature regions at each decoding step, plus a learned gating scalar (β) that scales the attended context — following the Show, Attend and Tell design |
| **Decoding** | Both greedy decoding and beam search (beam width 3) are implemented and compared |
| **Training objective** | Cross-entropy loss with a doubly-stochastic attention regularization term, encouraging the attention weights to sum to roughly 1 across the caption for each image region |
| **Evaluation** | Corpus-level BLEU-1 through BLEU-4 on the held-out test set, for both greedy and beam-search decoding |

Three model variants were trained and compared under this framework:

1. **Baseline** — additive attention, standard teacher-forced training.
2. **Scheduled sampling** — same architecture, but the probability of feeding the model's own previous prediction (instead of the ground-truth token) is increased over training, linearly annealing the teacher-forcing probability from 1.0 downward.
3. **Scaled dot-product attention** — the additive attention mechanism is replaced with a scaled dot-product formulation (as in Transformer-style attention), keeping the rest of the architecture and training procedure unchanged.

## Repository Structure

| File | Description |
|---|---|
| [`NNDL_CAe_2.ipynb`](./NNDL_CAe_2.ipynb) | Complete implementation: dataset preparation, tokenizer, encoder/decoder architecture, training loop, all three model variants, BLEU evaluation, and attention map visualizations. All cells were executed and outputs preserved. |
| [`CAe_Q2_report.pdf`](./CAe_Q2_report.pdf) | Written report: methodology, results, and discussion |
| [`NNDL_HWe.pdf`](./NNDL_HWe.pdf) | Original assignment specification |
| [`1502.03044v3.pdf`](./1502.03044v3.pdf) | Reference paper: *Show, Attend and Tell* — the base architecture this project implements |
| [`1506.03099v3.pdf`](./1506.03099v3.pdf) | Reference paper: *Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks* |

### Notebook outline

1. Prepare the dataset — load images, preprocess Persian captions, build the tokenizer, construct the PyTorch dataset
2. Create the model — EfficientNet-B4 encoder, attention module, custom LSTM decoder
3. Train the baseline model and evaluate with BLEU, beam search, and attention-map visualization
4. Scheduled sampling — modified decoder and training loop, evaluated the same way
5. Scaled dot-product attention — alternative attention mechanism, evaluated the same way

## Key Results

**Test-set BLEU scores across all three model variants:**

| Model | Decoding | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|---|---|
| Baseline (additive attention) | Greedy | **0.315** | **0.161** | 0.090 | 0.050 |
| Baseline (additive attention) | Beam (k=3) | 0.301 | 0.155 | **0.092** | **0.053** |
| Scheduled sampling | Greedy | 0.305 | 0.154 | 0.087 | 0.049 |
| Scheduled sampling | Beam (k=3) | 0.246 | 0.128 | 0.076 | 0.045 |
| Scaled dot-product attention | Greedy | 0.256 | 0.129 | 0.073 | 0.043 |
| Scaled dot-product attention | Beam (k=3) | 0.246 | 0.126 | 0.072 | 0.044 |

**The baseline additive-attention model performed best overall**, slightly outperforming both extensions on nearly every BLEU order. This is a useful negative result: neither scheduled sampling nor scaled dot-product attention improved captioning quality in this setting, likely because the dataset is comparatively small (10,000 training images) and both extensions primarily address failure modes — exposure bias and attention expressiveness — that become more pronounced at larger scale or longer training.

**Scheduled sampling slowed convergence rather than accelerating it**, plausibly because reducing teacher forcing early in training, before the decoder has learned a reliable language model, makes the training signal noisier without yet providing the exposure-bias benefit it is designed for.

**Attention maps qualitatively align with generated words**, confirming that the decoder learns to ground each generated token in a spatially relevant region of the image, consistent with the interpretability goal of the attention mechanism — though this alignment does not by itself translate into higher BLEU scores for the two extended variants.

**All three variants triggered early stopping around epoch 20–21** (of a maximum 50), indicating that validation BLEU plateaued well before the training budget was exhausted, and that additional epochs alone were unlikely to close the performance gap between variants.

## Reproducing the Results

The notebook is self-contained and was developed on Google Colab.

1. Open [`NNDL_CAe_2.ipynb`](./NNDL_CAe_2.ipynb) in Google Colab or Jupyter.
2. Run all cells from top to bottom. Key dependencies (`arabic-reshaper`, `python-bidi`, `hazm`, `torchinfo`) are installed within the notebook.
3. A GPU runtime is strongly recommended — the notebook trains three full encoder–decoder models with early stopping, each for up to 50 epochs.
4. The `coco-flickr-fa-40k` dataset is loaded from Google Drive in the original notebook; reproducing results requires access to an equivalent copy of this dataset.
5. All outputs (training curves, BLEU tables, generated captions, and attention-map visualizations) are already preserved in the notebook and can be reviewed directly on GitHub without re-execution.

## Notes on Scope

- Training uses a fixed random subsample of 10,000 images (500 validation, 500 test) from the full `coco-flickr-fa-40k` dataset, to keep training time manageable within the assignment's scope.
- The LSTM and attention modules are implemented from their mathematical definitions rather than using `nn.LSTM` or a pre-built attention layer, to demonstrate a working understanding of the underlying recurrence and attention mechanics.
- Persian text handling (normalization, tokenization, and correct right-to-left rendering in visualizations) uses `hazm`, `arabic-reshaper`, and `python-bidi`, since these are needed for both correct model input and legible figure output.
