#!/usr/bin/env python3
"""Render per-model 1x3 ROW result figures (for figure* spanning two columns) for the arXiv version, from the
arxiv_*.npz files built by convergence.py (no recomputation).  Each model gets
one figure with
  (a) NMSE vs iteration (convergence, oracle/frozen/adaptive),
  (b) parameter recovery vs iteration,
  (c) NMSE vs SNR.

Outputs (next to this script):
  fig_lin_stacked.pdf   (linear BG CS)
  fig_1bit_stacked.pdf  (one-bit CS)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42   # embed TrueType (Type 42), not Type 3
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "sans-serif"     # Helvetica-style figure text
matplotlib.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
matplotlib.rcParams["mathtext.fontset"] = "stixsans"
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CC = [(0.0, 0.4470, 0.7410), (0.8500, 0.3250, 0.0980), (0.9290, 0.6940, 0.1250)]
FIGSIZE = (7.16, 2.4)                # full text width (figure*); 1x3 row, ~4:3 per panel
LB, TK, LG, TT = 8, 7, 7.5, 9        # label, tick, legend, title font sizes


def _style(ax):
    ax.tick_params(labelsize=TK)
    ax.grid(True, which="both", alpha=0.4)


def _conv_panel(ax, d):                              # (a)
    it = np.arange(1, len(d["conv_o"]) + 1)
    ax.semilogy(it, d["conv_f"], "r--", lw=1.7, label="frozen")
    ax.semilogy(it, d["conv_a"], "b-", lw=1.7, label="adaptive")
    ax.semilogy(it, d["conv_o"], "k-", lw=1.7, label="oracle")
    ax.set_xlabel("iteration", fontsize=LB)
    ax.set_ylabel("NMSE", fontsize=LB)
    ax.set_xlim(1, len(it))
    ax.legend(fontsize=LG, loc="upper right")
    _style(ax)
    ax.set_title("(a)", fontsize=TT)


def _nmse_panel(ax, d, xlabel, xlim, ylim):          # (c)
    snr = d["snr_list"]
    ax.errorbar(snr, d["lf_m"], yerr=[d["lf_m"] - d["lf_lo"], d["lf_hi"] - d["lf_m"]],
                fmt="s--", color="r", lw=1.7, ms=5, capsize=3, label="frozen")
    ax.errorbar(snr, d["la_m"], yerr=[d["la_m"] - d["la_lo"], d["la_hi"] - d["la_m"]],
                fmt="^-", color="b", lw=1.7, ms=5, capsize=3, label="adaptive")
    ax.plot(snr, d["nmse_o"], "o-", color="k", lw=1.7, ms=5, label="oracle")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=LB)
    ax.set_ylabel("NMSE", fontsize=LB)
    ax.set_xlim(*xlim)
    if ylim[0] is not None:
        ax.set_ylim(*ylim)
    ax.legend(fontsize=LG, loc="lower left")
    _style(ax)
    ax.set_title("(c)", fontsize=TT)


def plot_linear():
    d = np.load(os.path.join(HERE, "arxiv_lin.npz"))
    p1m, p1s, p05m = d["p1m"], d["p1s"], d["p05m"]
    n_iter = p1m.shape[0]
    it = np.arange(1, n_iter + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=True)
    _conv_panel(ax1, d)

    for col, ci, lab in ((1, 0, r"$\rho$"), (2, 1, r"$\sigma_x^2$"), (0, 2, r"$\sigma_w^2$")):
        ax2.fill_between(it, p1m[:, col] - p1s[:, col], p1m[:, col] + p1s[:, col],
                         color=CC[ci], alpha=0.12, linewidth=0)
        ax2.plot(it, p1m[:, col], "-", color=CC[ci], lw=2.0, label=lab)
        ax2.plot(it, p05m[:, col], "--", color=CC[ci], lw=1.3)
    ax2.axhline(1, color="k", ls=":", lw=0.8)
    ax2.set_xlabel("iteration", fontsize=LB)
    ax2.set_ylabel("estimate / true value", fontsize=LB)
    ax2.set_xlim(1, n_iter)
    ax2.set_ylim(0, 4.5)
    ax2.legend(fontsize=LG, loc="upper right", ncols=3, columnspacing=0.9, handlelength=1.1)
    _style(ax2)
    ax2.set_title("(b)", fontsize=TT)

    _nmse_panel(ax3, d, "SNR [dB]", (-1, 21), (None, None))
    yl = ax3.get_ylim()
    ax3.set_ylim(yl[0] / 3, yl[1])

    out = os.path.join(HERE, "fig_lin_stacked.pdf")
    fig.savefig(out)
    print("Saved", out)


def plot_1bit():
    d = np.load(os.path.join(HERE, "arxiv_1bit.npz"))
    pAm, pAs = d["pAm"], d["pAs"]
    n_iter = pAm.shape[0]
    it = np.arange(1, n_iter + 1)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=FIGSIZE, constrained_layout=True)
    _conv_panel(ax1, d)
    # sub-decade log range: plain fixed ticks instead of the default "2 x 10^-1"
    ax1.set_ylim(0.07, 0.27)
    ax1.set_yticks([0.1, 0.2], labels=["0.1", "0.2"])
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    for col, lab in ((0, r"$\rho$"), (1, r"$\sigma_x^2$")):
        ax2.fill_between(it, pAm[:, col] - pAs[:, col], pAm[:, col] + pAs[:, col],
                         color=CC[col], alpha=0.12, linewidth=0)
        ax2.plot(it, pAm[:, col], "-", color=CC[col], lw=2.0, label=lab)
    ax2.axhline(1, color="k", ls=":", lw=0.8)
    ax2.set_xlabel("iteration", fontsize=LB)
    ax2.set_ylabel("estimate / true value", fontsize=LB)
    ax2.set_xlim(1, n_iter)
    ax2.set_ylim(0, 3.2)
    ax2.legend(fontsize=LG, loc="upper right")
    _style(ax2)
    ax2.set_title("(b)", fontsize=TT)

    _nmse_panel(ax3, d, "input SNR [dB]", (-11, 11), (4e-2, 1.3))

    out = os.path.join(HERE, "fig_1bit_stacked.pdf")
    fig.savefig(out)
    print("Saved", out)


if __name__ == "__main__":
    plot_linear()
    plot_1bit()
