# x^y mod 1997 subsets: hyperparameters that reached comprehension

Source: the learning-rate × weight-decay phase diagrams in
`researchdata_inuse/grokking/phase_diagram_strict_sub_dataset/x^y_mod_1997/` (NAS), run 2026-09-25 to 09-27
with `generate_grokking_phase_diagram.py`. Each `x^y_mod_<n>_train50_random/` folder is one subset size n:
operands x, y < n, labels x^y mod 1997, and a 50/50 train/val split. Each `lr…_wd…/` cell holds `meta.json`
and `00.log.csv`, which logs per-epoch train/val loss and accuracy and the learning rate.

Comprehension cells exist only at n = 397, 597, 797 and 1997. At n = 97, 197 and 297 every run cell ends in
memorization or confusion.

## Settings shared by every cell

These come from the cell logs and from the code at that time (commit 8556a5e; the model and optimizer
defaults are unchanged in the current code).

| setting | value |
|---|---|
| model | `transformer_for_grokking`: 2 layers, 4 heads, d_model 128, dropout 0.1, ReLU, fixed (non-trainable) position encoding, vocab ≥ 2000, context ≥ 50 |
| optimizer | AdamW, betas (0.9, 0.98), eps 1e-8 |
| learning-rate schedule | linear warmup over 10 epochs, then **constant** at the cell's learning rate (`min_lr = lr`, so the cosine stage is flat) |
| batch size | 65536 (`-bs 65536`); one optimizer step per batch, scheduler stepped per batch |
| loss | cross-entropy on the answer token |
| precision | bf16 autocast for training on CUDA, plus `torch.compile` |
| training data | the subset's train half only (plain training; the val half is never used for updates) |
| early stop | stops when train acc = 1.0 **and** val acc = 1.0; plus the "ineffective training" stop (loss mean > 1.5 with CV < 0.02 over 1000 epochs) and the loss-above-initial stop (`--enable_ineffective_training_stop`) |
| random seed | **none set**, so runs are not exactly reproducible |
| grid | lr: 11 log-spaced values, 1e-5 … 1e-2; wd: 0, 1, …, 10. Larger wd values in a row are skipped after two confusion cells, so most cells are `unknown` (never run) |

Epoch cap per n (`-epoch`): 97: 150000, 197: 40000, 297: 20000, 397: 15000, 597: 10000, 797: 5000, 1997: 2000.

### How cells are classified

Classification uses `plot_phase_diagram.py` defaults (high_acc 0.95, grokking_val_threshold 0.5) on the
last logged epoch:
- **confusion:** final train and val accuracy both < 0.95.
- **memorization:** final train ≥ 0.95, final val < 0.95.
- **comprehension:** both ≥ 0.95, and val accuracy was already ≥ 0.5 at the first epoch train reached 0.95.
  Train and val rose together.
- **grokking:** both ≥ 0.95, but val was still < 0.5 when train reached 0.95. Val caught up later.

## Comprehension cells

| n | lr | wd | epochs run (cap) | train ≥ 0.95 at | val ≥ 0.5 at | val ≥ 0.95 at | final train / val |
|---|---|---|---|---|---|---|---|
| 397 | 6.3096e-4 | 1 | 14,792 (15,000), stopped at 1.0/1.0 | 7,122 | 7,032 | 13,416 | 1.000 / 1.000 |
| 397 | 1.2589e-3 | 1 | 8,366 (15,000), stopped at 1.0/1.0 | 3,119 | 3,022 | 4,764 | 1.000 / 1.000 |
| 597 | 6.3096e-4 | 1 | 10,000 (10,000) | 4,805 | 4,645 | 4,881 | 0.9992 / 0.9990 |
| 797 | 6.3096e-4 | 0 | 5,000 (5,000) | 3,354 | 3,170 | 3,449 | 0.9999 / 0.9912 |
| 1997 | 6.3096e-4 | 0 | 2,000 (2,000) | 973 | 522 | 973 | 0.9630 / 0.9827 |
| 1997 | 1.2589e-3 | 0 | 2,000 (2,000) | 873 | 435 | 877 | 1.0000 / 0.9995 |
| 1997 | 2.5119e-3 | 0 | 2,000 (2,000) | 710 | 429 | 711 | 0.9993 / 0.9992 |

Phases next to these cells (wd 0 / 1 / 2 / 3; "–" = not run):

| n | lr 6.3096e-4 | lr 1.2589e-3 | lr 2.5119e-3 |
|---|---|---|---|
| 397 | mem / **COMP** / conf / conf | mem / **COMP** / conf / conf | mem / conf / conf / – |
| 597 | conf / **COMP** / conf / conf | conf / conf / – / – | conf / conf / – / – |
| 797 | **COMP** / conf / conf / – | conf / conf / – / – | conf / conf / – / – |
| 1997 | **COMP** / conf / conf / – | **COMP** / conf / conf / – | **COMP** / conf / conf / – |

## Reuse

- **Chosen settings** (constant lr after a 10-epoch warmup):

  | n | lr | wd |
  |---|---|---|
  | 397, 597 | 6.3096e-4 | 1 |
  | 797 | 6.3096e-4 | 0 |
  | 1997 | 1.2589e-3 | 0 |

  - lr 6.3096e-4 is the only learning rate that reached comprehension at every n where any cell did.
  - At n = 1997, lr 1.2589e-3 is chosen instead, because it ends cleaner: train/val 1.000/0.9995, against
    0.963/0.983 at 6.3096e-4.
  - At n = 397, lr 1.2589e-3 with wd 1 also works and got there about twice as fast (val ≥ 0.95 at epoch
    4,764 vs 13,416).
- **Epochs.** Comprehension takes thousands of epochs at constant lr: about 3,000–7,000 before train reaches
  0.95 at n = 397–797. The caps at n = 597 and 797 (10,000 and 5,000) were close to the onset. Some
  neighbouring "confusion" cells there may only be under-trained.
- **Larger n learns the rule more easily.** At n = 1997 three learning rates reach comprehension within
  1,000 epochs.
- **Weight decay must stay small.** wd ≥ 2 gives confusion everywhere in this grid.

Single run with the current code (one cell, constant lr):

    python generate_grokking.py -dpath <subset dataset folder> --modulus 397 -lr 6.3096e-4 -minlr 6.3096e-4 \
        -wd 1 -bs 65536 -epoch 15000 -s <seed>

The same optimizer and schedule in the misalignment script (`--scheduler fixed` is constant lr after the
10-epoch modular warmup; AdamW betas (0.9, 0.98) are the modular default):

    python misalignment_measurement_2.py --dataset modular --modulus 397 --dataset_path <subset dataset folder> \
        --augmentation none --scheduler fixed --learning_rate 6.3096e-4 --weight_decay 1 --epochs <E> \
        --train_gradient_weight_function 1 --val_gradient_weight_function 0 --random_seed <seed>

## Differences from the misalignment runs so far

- **Schedule and weight decay.** The misalignment sweeps (`tool/results/grokking_mod1997_noise`,
  `tool/results/grokking_mod1997_weights`) used lr 1e-3 with a **cosine** schedule down to 1e-4, wd 0, and
  3,000 epochs. The phase diagram used a constant lr, wd 0–1, and up to 15,000 epochs.
- **Data.** The phase-diagram subsets come from a different master table, with a different row order and so a
  different train/val split. `dataset_mod1997_subsets_repeat3` (seed 10086) and
  `dataset_mod1997_subsets_noise*` (seed 2026) are each different again. The misalignment script also
  re-splits train+val into its own A/B halves with `--random_seed`.
- **Seed.** The phase-diagram runs set no seed. Comprehension at a given cell is a single unseeded run and may
  depend on the seed. For example, clean n=997 at 0.9/0.1 in the misalignment runs grokked fully with one
  seed and not with another.
