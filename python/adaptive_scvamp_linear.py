#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy>=1.26,<3",
#     "matplotlib>=3.8,<4",
# ]
# ///
"""Adaptive SC-VAMP, linear Bernoulli-Gaussian CS.  Python port of
codes/test_adaptive_scvamp_linear.m (same model, modules, and EM updates).

Combined 1x2 result figure:
  (a) hyperparameter estimates vs iteration, fixed mismatched start,
      mean of --trials-a trials with +/-1 sigma band (adaptive, beta=1 & 0.5);
  (b) converged NMSE vs SNR with RANDOMIZED initial parameters per trial,
      geometric mean +/- 1 sigma (log domain) for adaptive and
      frozen-parameter SC-VAMP; oracle (true params) reference.

Each module self-tunes its own factor (Module B -> (rho, sigma_x^2),
Module A -> nv) by a per-module EM M-step.  In each trial of (b), adaptive
and frozen SHARE the same random initial draw.

Run (full, 1000 trials/point):    uv run adaptive_scvamp_linear.py
Quick check:                      uv run adaptive_scvamp_linear.py --trials-b 30
Outputs (next to this script):    adaptive_scvamp_linear_results.npz,
                                  fig_lin_results.pdf
"""

# Trial-level multiprocessing below; keep BLAS single-threaded (set before numpy).
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# ----------------------------------------------------------
#  Model / experiment parameters (defaults; see argparse)
# ----------------------------------------------------------
N        = 2000
M        = 1000
RHO_TRUE = 0.1
SX_TRUE  = 1.0
N_ITER   = 25

SNR_A    = 20            # Part A: SNR [dB], fixed mismatched start
RHO0_A   = 0.30          #   rho at 3x truth
SX0_A    = 0.50          #   sx  at 0.5x truth
NVSC0_A  = 4.0           #   nv  at 4x truth

SNR_LIST = (0, 5, 10, 15, 20)   # Part B sweep


# ----------------------------------------------------------
#  SC-VAMP modules (direct ports of the MATLAB local functions)
# ----------------------------------------------------------
def module_a(x_in, v_in, y, A, nv):
    """Module A -- LMMSE observation module; returns its own EM noise estimate."""
    M_, N_ = A.shape
    c      = v_in / (v_in + nv)
    x_post = x_in + c * (A.T @ (y - A @ x_in))
    alpha  = np.clip(1.0 - (M_ / N_) * c, 1e-10, 1 - 1e-10)
    v_out  = (alpha / (1 - alpha)) * v_in
    x_out  = (x_post - alpha * x_in) / (1 - alpha)
    nv_hat = np.sum((y - A @ x_post) ** 2) / M_ + c * nv
    return x_out, v_out, nv_hat


def module_b(x_in, v_in, rho, sx):
    """Module B -- BG denoiser; returns its own EM prior estimates."""
    p0    = (1 - rho) / np.sqrt(2 * np.pi * v_in) * np.exp(-x_in**2 / (2 * v_in))
    p1    = rho / np.sqrt(2 * np.pi * (sx + v_in)) * np.exp(-x_in**2 / (2 * (sx + v_in)))
    gamma = p1 / (p0 + p1)

    scale  = sx / (sx + v_in)
    mu     = scale * x_in
    nu     = sx * v_in / (sx + v_in)
    x_post = gamma * mu

    alpha = scale * np.mean(gamma + sx * x_in**2 * p0 * p1
                            / v_in / (sx + v_in) / (p0 + p1) ** 2)
    alpha = np.clip(alpha, 1e-10, 1 - 1e-10)
    v_out = (alpha / (1 - alpha)) * v_in
    x_out = (x_post - alpha * x_in) / (1 - alpha)

    rho_hat = np.mean(gamma)
    sx_hat  = np.sum(gamma * (mu**2 + nu)) / max(np.sum(gamma), np.finfo(float).tiny)
    return x_out, v_out, x_post, rho_hat, sx_hat


def run_scvamp(y, A, x_true, rho, sx, nv, do_em, em_damp, n_iter):
    """Two-module SC-VAMP for linear BG CS; per-module EM if do_em."""
    _, N_    = A.shape
    x_out_b  = np.zeros(N_)
    v_out_b  = rho * sx
    nmse     = np.zeros(n_iter)
    par_hist = np.zeros((n_iter, 3))          # cols [nv rho sx]

    for t in range(n_iter):
        par_hist[t] = (nv, rho, sx)

        x_out_a, v_out_a, nv_hat = module_a(x_out_b, v_out_b, y, A, nv)
        x_out_b, v_out_b, x_post_b, rho_hat, sx_hat = module_b(x_out_a, v_out_a, rho, sx)

        nmse[t] = np.mean((x_true - x_post_b) ** 2)

        if do_em:
            rho = (1 - em_damp) * rho + em_damp * rho_hat
            sx  = (1 - em_damp) * sx + em_damp * sx_hat
            nv  = (1 - em_damp) * nv + em_damp * nv_hat
            rho = min(max(rho, 1e-3), 0.80)
            sx  = min(max(sx, 1e-4), 1e2)
            nv  = min(max(nv, 1e-10), 1e2)

    return nmse, par_hist


def gen_linear(rng, n, m, rho, sx, snr_db):
    """BG signal, fixed-spectrum RRI matrix, and noisy measurements."""
    x = (rng.random(n) < rho) * np.sqrt(sx) * rng.standard_normal(n)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A  = U @ np.hstack([np.eye(m), np.zeros((m, n - m))]) @ V.T
    yc = A @ x
    nv = np.var(yc, ddof=1) / 10 ** (snr_db / 10)
    y  = yc + np.sqrt(nv) * rng.standard_normal(m)
    return x, A, y, nv


def geostat(v):
    """Geometric mean and +/-1 sigma band in the log10 domain (log-scale plots)."""
    l  = np.log10(np.maximum(v, np.finfo(float).tiny))
    mu, sd = np.mean(l), np.std(l, ddof=1)
    return 10**mu, 10 ** (mu - sd), 10 ** (mu + sd)


# ----------------------------------------------------------
#  Parallel workers (top-level for pickling)
# ----------------------------------------------------------
_G = {}


def _init_worker(A):
    _G["A"] = A


def _trial_part_a(seed):
    rng = np.random.default_rng(seed)
    x, A, y, nv = gen_linear(rng, N, M, RHO_TRUE, SX_TRUE, SNR_A)
    _, p1  = run_scvamp(y, A, x, RHO0_A, SX0_A, NVSC0_A * nv, True, 1.0, N_ITER)
    _, p05 = run_scvamp(y, A, x, RHO0_A, SX0_A, NVSC0_A * nv, True, 0.5, N_ITER)
    truth = np.array([nv, RHO_TRUE, SX_TRUE])
    return p1 / truth, p05 / truth


def _trial_part_b(arg):
    seed, snr_db = arg
    rng = np.random.default_rng(seed)
    A   = _G["A"]

    x  = (rng.random(N) < RHO_TRUE) * np.sqrt(SX_TRUE) * rng.standard_normal(N)
    yc = A @ x
    nv = np.var(yc, ddof=1) / 10 ** (snr_db / 10)
    y  = yc + np.sqrt(nv) * rng.standard_normal(M)
    sp = np.mean(x**2)

    # random initial parameters (wide mismatch); adaptive and frozen SHARE them
    rho0 = 0.02 + (0.6 - 0.02) * rng.random()
    sx0  = SX_TRUE * (0.1 + (10 - 0.1) * rng.random())   # +/-10 dB
    nv0  = nv * (0.1 + (10 - 0.1) * rng.random())        # +/-10 dB

    mo, _ = run_scvamp(y, A, x, RHO_TRUE, SX_TRUE, nv, False, 1.0, N_ITER)
    ma, _ = run_scvamp(y, A, x, rho0, sx0, nv0, True, 1.0, N_ITER)
    mf, _ = run_scvamp(y, A, x, rho0, sx0, nv0, False, 1.0, N_ITER)
    return mo[-1] / sp, ma[-1] / sp, mf[-1] / sp


# ----------------------------------------------------------
#  Main
# ----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials-a", type=int, default=50,
                    help="Part A trials (parameter recovery)")
    ap.add_argument("--trials-b", type=int, default=1000,
                    help="Part B trials per SNR point")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel worker processes")
    ap.add_argument("--seed", type=int, default=42, help="master RNG seed")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()

    ss = np.random.SeedSequence(args.seed)
    seeds_a = ss.spawn(args.trials_a)
    master  = np.random.default_rng(ss.spawn(1)[0])

    # ---- Part A: parameter recovery (fixed SNR, fixed mismatched start) ----
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_trial_part_a, seeds_a,
                          chunksize=max(1, args.trials_a // (args.workers * 4) or 1)))
    P1  = np.stack([r[0] for r in res], axis=2)   # (n_iter, 3, trials)
    P05 = np.stack([r[1] for r in res], axis=2)
    p1m, p1s = P1.mean(axis=2), P1.std(axis=2, ddof=1)
    p05m = P05.mean(axis=2)
    print(f"Part A done ({args.trials_a} trials, {time.time()-t0:.0f} s)")

    # ---- Part B: NMSE vs SNR, randomized initial parameters ----
    U, _ = np.linalg.qr(master.standard_normal((M, M)))
    V, _ = np.linalg.qr(master.standard_normal((N, N)))
    A = U @ np.hstack([np.eye(M), np.zeros((M, N - M))]) @ V.T   # fixed RRI matrix

    snr_list = np.array(SNR_LIST, dtype=float)
    nmse_o = np.zeros(len(snr_list))
    la = np.zeros((len(snr_list), 3))            # cols [m lo hi]
    lf = np.zeros((len(snr_list), 3))

    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker, initargs=(A,)) as ex:
        for s, snr_db in enumerate(snr_list):
            seeds = ss.spawn(args.trials_b)
            res = np.array(list(ex.map(
                _trial_part_b, [(sd, snr_db) for sd in seeds],
                chunksize=max(1, args.trials_b // (args.workers * 4) or 1))))
            to, ta, tf = res[:, 0], res[:, 1], res[:, 2]
            nmse_o[s] = np.median(to)
            la[s] = geostat(ta)
            lf[s] = geostat(tf)
            print(f"SNR {snr_db:3.0f} dB: oracle={nmse_o[s]:.3e}  "
                  f"adaptive={la[s,0]:.3e}  frozen={lf[s,0]:.3e}  "
                  f"({time.time()-t0:.0f} s)")

    # ---- Save results, then plot FROM THE SAVED FILE ----
    npz_path = os.path.join(out_dir, "adaptive_scvamp_linear_results.npz")
    np.savez(npz_path,
             p1m=p1m, p1s=p1s, p05m=p05m, snr_list=snr_list, nmse_o=nmse_o,
             la_m=la[:, 0], la_lo=la[:, 1], la_hi=la[:, 2],
             lf_m=lf[:, 0], lf_lo=lf[:, 1], lf_hi=lf[:, 2],
             N=N, M=M, rho_true=RHO_TRUE, sx_true=SX_TRUE, snr_A=SNR_A,
             n_iter=N_ITER, n_trials_A=args.trials_a, n_trials_B=args.trials_b,
             seed=args.seed)
    print(f"Saved {npz_path}")

    plot_results(npz_path, os.path.join(out_dir, "fig_lin_results.pdf"))
    print(f"Total {time.time()-t0:.0f} s")


def plot_results(npz_path, pdf_path):
    """Redraw the combined 1x2 figure from the stored .npz (no recomputation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path)
    n_iter = int(d["n_iter"])
    it = np.arange(1, n_iter + 1)
    cc = [(0.0, 0.4470, 0.7410), (0.8500, 0.3250, 0.0980), (0.9290, 0.6940, 0.1250)]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18 / 2.54, 6.6 / 2.54), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=15)

    # ---- (a) parameter recovery ----
    p1m, p1s, p05m = d["p1m"], d["p1s"], d["p05m"]
    for col, ci, lab in ((1, 0, r"$\rho$"), (2, 1, r"$\sigma_x^2$"),
                         (0, 2, r"$\sigma_w^2$")):
        ax1.fill_between(it, p1m[:, col] - p1s[:, col], p1m[:, col] + p1s[:, col],
                         color=cc[ci], alpha=0.12, linewidth=0)
        ax1.plot(it, p1m[:, col], "-", color=cc[ci], lw=2.2, label=lab)
        ax1.plot(it, p05m[:, col], "--", color=cc[ci], lw=1.4)
    ax1.axhline(1, color="k", ls=":", lw=0.8)
    ax1.set_xlabel("iteration", fontsize=17)
    ax1.set_ylabel("estimate / true value", fontsize=15)
    ax1.set_xlim(1, n_iter)
    ax1.set_ylim(0, max(4.5, NVSC0_A + 0.5))
    ax1.legend(fontsize=13, loc="upper right")
    ax1.grid(True, alpha=0.4)
    ax1.set_title("(a)", fontsize=16)

    # ---- (b) NMSE vs SNR ----
    snr = d["snr_list"]
    ax2.errorbar(snr, d["lf_m"], yerr=[d["lf_m"] - d["lf_lo"], d["lf_hi"] - d["lf_m"]],
                 fmt="s--", color="r", lw=2, ms=7, capsize=3, label="frozen")
    ax2.errorbar(snr, d["la_m"], yerr=[d["la_m"] - d["la_lo"], d["la_hi"] - d["la_m"]],
                 fmt="^-", color="b", lw=2, ms=7, capsize=3, label="adaptive")
    ax2.plot(snr, d["nmse_o"], "o-", color="k", lw=2, ms=7, label="oracle")
    ax2.set_yscale("log")
    ax2.set_xlabel("SNR [dB]", fontsize=17)
    ax2.set_ylabel("NMSE", fontsize=17)
    ax2.set_xlim(-1, 21)
    yl = ax2.get_ylim()
    ax2.set_ylim(yl[0] / 3, yl[1])
    ax2.legend(fontsize=12, loc="lower left")
    ax2.grid(True, which="both", alpha=0.4)
    ax2.set_title("(b)", fontsize=16)

    fig.savefig(pdf_path)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
