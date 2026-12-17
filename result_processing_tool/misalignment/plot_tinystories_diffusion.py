"""Next-token accuracy gap of Pythia, MDLM and BD3-LM (block diffusion) on TinyStories.

Reads the run folders under ``--root`` (pythia_tinystory/, mdlm_tinystory/,
bd3lm_tinystory/ of misalignment_of_low_loss_regions on the NAS) and writes

* tinystories_diffusion_gap_curves.{pdf,png}: accuracy gap over training,
  0.1M, 1M, 1M at 1,540 epochs and 10M tokens per half, both directions; the
  MDLM runs appear with their own logged masked-token gap;
* tinystories_diffusion_gap_by_block_size.{pdf,png}: final gap against block
  size, with Pythia as the reference;
* tinystories_diffusion_final_gaps.csv: every final value plotted.

The gap is train-half accuracy minus ascended-half accuracy of predicting one
token from its clean left context. For Pythia this is its logged accuracy gap;
BD3-LM logs it as next_token_accuracy_gap. The MDLM runs predate that column:
their finals come from a separate check on the final models (4096 shared
(window, position) pairs, NEXT_TOKEN_CHECK below).

Pythia and block 1 with every token masked have up to three seeds (42, 43,
44); seed 42 is drawn heavy, the others light.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DIRECTIONS = ("a_as_train_b_as_val", "b_as_train_a_as_val")
DIRECTION_LABEL = {"a_as_train_b_as_val": "A trained, B ascended", "b_as_train_a_as_val": "B trained, A ascended"}
SIZES = ("0.1M", "1M", "10M")
SIZE_TAG = {"0.1M": "half100k", "1M": "half1m", "10M": "half10m"}
BD3_EPOCHS = {"0.1M": "1540epoch", "1M": "163epoch", "10M": "163epoch"}
SEEDS = (42, 43, 44)
BLOCKS = (1, 4, 16, 64, 512)

# Final next-token gaps of the MDLM runs (A trained / B trained), from the
# separate check on the final models; the runs did not log this column.
NEXT_TOKEN_CHECK = {
    ("MDLM", "0.1M"): (0.560, 0.612),
    ("MDLM", "1M"): (0.035, 0.158),
    ("MDLM, 1,540 epochs", "1M"): (0.290, 0.275),
    ("MDLM", "10M"): (0.021, 0.034),
}

INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
PYTHIA = INK
AUTOREGRESSIVE = "#f47230"  # block 1, every token masked
# Ordinal blue ramp for block size, light (small blocks) to dark (MDLM).
BLOCK_COLOR = {1: "#84b9f3", 4: "#519ced", 16: "#257de0", 64: "#1b64be", 512: "#0e3d7e"}
SIZE_COLOR = {"0.1M": "#84b9f3", "1M": "#1b64be", "10M": "#0e3d7e"}


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def curve(run, direction, column):
    rows = read_rows(run / f"optimization_{direction}.csv")
    return [int(r["step"]) for r in rows], [float(r[column]) for r in rows]


def runs(root):
    """(model label, size, seed) -> (run folder, gap column, colour, line style)."""
    found = {}
    for size in SIZES:
        for seed in SEEDS:
            pythia = root / "pythia_tinystory" / (f"pythia14m_tinystories_{SIZE_TAG[size]}_w08_02_seed{seed}_"
                                                  + ("163epoch" if size == "10M" else "20ksteps"))
            if pythia.exists():
                found[("Pythia", size, seed)] = (pythia, "abs_accuracy_gap")
        if size not in BD3_EPOCHS:
            continue
        for seed in SEEDS:
            run = (root / "bd3lm_tinystory"
                   / f"bd3lm14m_b1_p1_tinystories_{SIZE_TAG[size]}_w08_02_seed{seed}_{BD3_EPOCHS[size]}")
            if run.exists():
                found[("Block 1, all masked", size, seed)] = (run, "next_token_accuracy_gap")
        for block in BLOCKS:
            run = (root / "bd3lm_tinystory"
                   / f"bd3lm14m_b{block}_tinystories_{SIZE_TAG[size]}_w08_02_seed42_{BD3_EPOCHS[size]}")
            if run.exists():
                found[(f"Block {block}", size, 42)] = (run, "next_token_accuracy_gap")
    return found


SEED_WEIGHT = {42: dict(linewidth=2), 43: dict(linewidth=1.1, alpha=0.6), 44: dict(linewidth=1.1, alpha=0.6)}


def style(label, seed):
    if label == "Pythia":
        return dict(color=PYTHIA, linestyle=(0, (5, 2)), **SEED_WEIGHT[seed])
    if label == "Block 1, all masked":
        return dict(color=AUTOREGRESSIVE, **SEED_WEIGHT[seed])
    return dict(color=BLOCK_COLOR[int(label.split()[1])], linewidth=1.6)


def legend_name(label, seed):
    if label in ("Pythia", "Block 1, all masked"):
        return f"{label} (seed {seed})"
    if label == "Block 512":
        return "Block 512 (= MDLM)"
    return label


def legend_group(label, seed):
    """Curve legend entry: seed 42 on its own, the lighter seeds together."""
    if label in ("Pythia", "Block 1, all masked") and seed != 42:
        return f"{label} (seeds 43, 44)"
    return legend_name(label, seed)


def axes_style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)


# The MDLM runs predate the next-token column; their logs hold the averaged
# masked-token gap (and, for the 1,540-epoch run, the 5% low-rate gap).
MDLM_RUNS = {
    "0.1M": "mdlm14m_tinystories_half100k_w08_02_seed42_20ksteps",
    "1M": "mdlm14m_tinystories_half1m_w08_02_seed42_20ksteps",
    "1M, 1,540 epochs": "mdlm14m_tinystories_half1m_w08_02_seed42_1540epoch",
    "10M": "mdlm14m_tinystories_half10m_w08_02_seed42_163epoch",
}
MDLM_CHECK_KEY = {"0.1M": ("MDLM", "0.1M"), "1M": ("MDLM", "1M"),
                  "1M, 1,540 epochs": ("MDLM, 1,540 epochs", "1M"), "10M": ("MDLM", "10M")}
MASKED_STYLE = dict(color=BLOCK_COLOR[512], linestyle=(0, (1, 1.2)), linewidth=1.8)
LOW_RATE_STYLE = dict(color=BLOCK_COLOR[512], linestyle=(0, (6, 2, 1, 2)), linewidth=1.5)
CHECK_LABEL = "MDLM run: next-token gap of the final model (separate check)"


def plot_curves(found, root, output):
    panels = ("0.1M", "1M", "1M, 1,540 epochs", "10M")
    figure, grid = plt.subplots(len(panels), 2, figsize=(11, 14.5), sharey="row")
    for row, panel in enumerate(panels):
        size = panel.split(",")[0]
        for column, direction in enumerate(DIRECTIONS):
            ax = grid[row][column]
            axes_style(ax)
            order = [key for key in found if key[1] == size and key[0] != "Pythia"] if panel == size else []
            order.sort(key=lambda key: (key[0] != "Block 1, all masked", int(key[0].split()[1])
                                        if key[0].startswith("Block ") and "," not in key[0] else 0, key[2]))
            pythia = sorted(key for key in found if key[:2] == ("Pythia", size))
            for key in [*order, *pythia]:
                run, gap_column = found[key]
                steps, gaps = curve(run, direction, gap_column)
                ax.plot(steps, gaps, label=legend_group(key[0], key[2]), **style(key[0], key[2]))
            mdlm = root / "mdlm_tinystory" / MDLM_RUNS[panel]
            steps, gaps = curve(mdlm, direction, "abs_accuracy_gap")
            ax.plot(steps, gaps, label="MDLM run: masked-token gap (averaged over mask rates)", **MASKED_STYLE)
            if "low_rate_accuracy_gap" in read_rows(mdlm / f"optimization_{direction}.csv")[0]:
                ax.plot(*curve(mdlm, direction, "low_rate_accuracy_gap"),
                        label="MDLM run: masked-token gap at 5% masked", **LOW_RATE_STYLE)
            ax.plot([steps[-1]], [NEXT_TOKEN_CHECK[MDLM_CHECK_KEY[panel]][column]], marker="o", markersize=8,
                    markerfacecolor=SURFACE, markeredgecolor=BLOCK_COLOR[512], markeredgewidth=2,
                    linestyle="none", label=CHECK_LABEL, clip_on=False, zorder=5)
            if "," in panel:
                ax.annotate("Pythia, 163 epochs", (21000, 0.9), xytext=(6, 0), textcoords="offset points",
                            color=INK, fontsize=9, va="center")
            # 10M gaps stay below 0.3: give that row its own scale so the models can be told apart.
            ax.set_ylim(*((-0.005, 0.3) if size == "10M" else (-0.02, 1.02)))
            ax.set_xlim(0, steps[-1] * 1.025)
            budget = {"0.1M": "1,540 epochs", "1M": "163 epochs", "10M": "163 epochs"}.get(panel, "1,540 epochs")
            ax.set_title(f"{size} tokens per half, {budget} · {DIRECTION_LABEL[direction]}", color=INK,
                         fontsize=10.5, loc="left")
            ax.set_xlabel("Optimizer step", color=INK)
            if column == 0:
                ax.set_ylabel("Accuracy gap", color=INK)
    collected = {}
    for ax in grid.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            collected.setdefault(label, handle)
    wanted = ["Pythia (seed 42)", "Pythia (seeds 43, 44)", "Block 1, all masked (seed 42)",
              "Block 1, all masked (seeds 43, 44)", "Block 1", "Block 4",
              "Block 16", "Block 64", "Block 512 (= MDLM)", "MDLM run: masked-token gap (averaged over mask rates)",
              "MDLM run: masked-token gap at 5% masked", CHECK_LABEL]
    labels = [label for label in wanted if label in collected]
    handles = [collected[label] for label in labels]
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5,
                  bbox_to_anchor=(0.5, 0.0))
    figure.suptitle("TinyStories misalignment: accuracy gap (train half minus ascended half)\n"
                    "Next-token gap (one token predicted from its left context), except the navy dotted and\n"
                    "dash-dot lines: the MDLM runs' own masked-token gaps. The 10M row has its own y scale.", color=INK, fontsize=12, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.095, 1, 0.955), h_pad=1.5)
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"tinystories_diffusion_gap_curves.{suffix}", dpi=200, facecolor=SURFACE)
    plt.close(figure)


def final_values(found):
    """Rows of (model, size, seed, source, gap A trained, gap B trained)."""
    rows = []
    for (label, size, seed), (run, column) in found.items():
        gaps = [curve(run, direction, column)[1][-1] for direction in DIRECTIONS]
        rows.append((legend_name(label, seed), size, seed, f"{run.parent.name}/{run.name}", *gaps))
    for (label, size), gaps in NEXT_TOKEN_CHECK.items():
        rows.append((label, size, 42, "separate next-token check on the final models", *gaps))
    order = {legend_name(label, seed): rank for rank, (label, seed) in
             enumerate((label, seed) for label in ("Pythia", "Block 1, all masked") for seed in SEEDS)}
    rows.sort(key=lambda r: (SIZES.index(r[1]), order.get(r[0], len(order)), r[0]))
    return rows


PYTHIA_X = 0.25  # its own column, left of block 1


def plot_by_block_size(found, rows, output):
    figure, grid = plt.subplots(1, 2, figsize=(11.5, 5.6), sharey=True)
    lookup = {(r[0], r[1]): r[4:] for r in rows}
    hollow = dict(markerfacecolor=SURFACE, markeredgewidth=2, linestyle="none")
    for column, direction in enumerate(DIRECTIONS):
        ax = grid[column]
        axes_style(ax)
        for size in SIZES:
            color = SIZE_COLOR[size]
            points = []
            for block in BLOCKS:
                name = legend_name(f"Block {block}", 42)
                if (name, size) in lookup:
                    points.append((block, lookup[(name, size)][column]))
                elif block == 512 and ("MDLM", size) in lookup:
                    points.append((block, lookup[("MDLM", size)][column]))
            pythia = [lookup[(legend_name("Pythia", seed), size)][column] for seed in SEEDS
                      if (legend_name("Pythia", seed), size) in lookup]
            ax.axhline(sum(pythia) / len(pythia), color=color, linestyle=(0, (5, 2)), linewidth=1, alpha=0.9,
                       zorder=1)
            ax.plot([PYTHIA_X] * len(pythia), pythia, marker="o", markersize=8, color=color, linestyle="none",
                    zorder=3)
            ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=2, zorder=2,
                    label=f"{size} tokens per half")
            for block, value in points:
                logged = (legend_name(f"Block {block}", 42), size) in lookup
                ax.plot([block], [value], marker="o", markersize=8, color=color, markeredgecolor=color,
                        **({"linestyle": "none"} if logged else hollow), zorder=3)
            if ("MDLM", size) in lookup and (legend_name("Block 512", 42), size) in lookup:
                ax.plot([512], [lookup[("MDLM", size)][column]], marker="o", markersize=8,
                        markeredgecolor=color, **hollow, zorder=3)
            for seed, filled in ((42, True), (43, False), (44, False)):
                name = legend_name("Block 1, all masked", seed)
                if (name, size) in lookup:
                    ax.plot([1], [lookup[(name, size)][column]], marker="D", markersize=8,
                            color=AUTOREGRESSIVE, markeredgecolor=AUTOREGRESSIVE, zorder=4,
                            **({"linestyle": "none"} if filled else hollow))
        if ("MDLM, 1,540 epochs", "1M") in lookup:
            ax.plot([512], [lookup[("MDLM, 1,540 epochs", "1M")][column]], marker="s", markersize=8,
                    markeredgecolor=SIZE_COLOR["1M"], **hollow, zorder=3)
        ax.axvline(0.5, color=GRID, linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([PYTHIA_X, *BLOCKS], ["Pythia", "1", "4", "16", "64", "512\n(MDLM)"])
        ax.set_xlim(0.18, 800)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("Block size (tokens denoised jointly)", color=INK)
        if column == 0:
            ax.set_ylabel("Final next-token accuracy gap", color=INK)
        ax.set_title(DIRECTION_LABEL[direction], color=INK, fontsize=11, loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SIZE_COLOR[size], linewidth=2, marker="o", markersize=7,
                      label=f"{size} tokens per half") for size in SIZES]
    handles += [
        Line2D([], [], color=INK_2, linestyle=(0, (5, 2)), linewidth=1,
               label="Pythia, same data size (dots: seeds, dashed: mean)"),
        Line2D([], [], color=INK_2, marker="o", markersize=7, markerfacecolor=SURFACE, markeredgewidth=2,
               linestyle="none", label="MDLM run, separate next-token check"),
        Line2D([], [], color=INK_2, marker="s", markersize=7, markerfacecolor=SURFACE, markeredgewidth=2,
               linestyle="none", label="MDLM 1M, 1,540 epochs (check)"),
        Line2D([], [], color=AUTOREGRESSIVE, marker="D", markersize=7, linestyle="none",
               label="Block 1, all masked, seed 42"),
        Line2D([], [], color=AUTOREGRESSIVE, marker="D", markersize=7, markerfacecolor=SURFACE,
               markeredgewidth=2, linestyle="none", label="Block 1, all masked, seeds 43, 44"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5,
                  bbox_to_anchor=(0.5, 0.0))
    figure.suptitle("Final next-token accuracy gap against block size, with Pythia at the same data size",
                    color=INK, fontsize=12.5, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.15, 1, 0.96))
    for suffix in ("pdf", "png"):
        figure.savefig(output / f"tinystories_diffusion_gap_by_block_size.{suffix}", dpi=200, facecolor=SURFACE)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True,
                        help="folder holding pythia_tinystory/, mdlm_tinystory/ and bd3lm_tinystory/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    found = runs(args.root)
    rows = final_values(found)
    with open(args.output / "tinystories_diffusion_final_gaps.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "tokens_per_half", "seed", "source",
                         "next_token_gap_a_trained_b_ascended", "next_token_gap_b_trained_a_ascended"])
        writer.writerows([*r[:4], f"{r[4]:.4f}", f"{r[5]:.4f}"] for r in rows)
    plot_curves(found, args.root, args.output)
    plot_by_block_size(found, rows, args.output)
    for row in rows:
        print(f"{row[1]:5} {row[0]:36} {row[4]:.3f} {row[5]:.3f}")


if __name__ == "__main__":
    main()
