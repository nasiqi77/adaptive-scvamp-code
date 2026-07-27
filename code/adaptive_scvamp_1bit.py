#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "numpy>=1.26,<3",
#     "scipy>=1.11,<2",
#     "matplotlib>=3.8,<4",
# ]
# ///
"""Adaptive SC-VAMP, one-bit CS  y = sign(A x + w).  Python port of
codes/test_adaptive_scvamp_1bit_all.m (same model, modules, and EM updates).

A RRI (delta = M/N = 2), x ~ BG, sw2 = 1 fixed (scale reference; only
(rho, sigma_x^2) identifiable and tuned).  Combined 1x2 result figure:
  (c) hyperparameter estimates vs iteration, fixed mismatched start,
      mean of --trials-a trials with +/-1 sigma band;
  (d) converged NMSE vs input SNR with RANDOMIZED initial parameters,
      geometric mean +/- 1 sigma (log domain) for adaptive and
      frozen-parameter SC-VAMP; oracle (true params) reference.

In each trial of (d), adaptive and frozen SHARE the same random initial draw.

Run (full, 1000 trials/point):    uv run adaptive_scvamp_1bit.py
Quick check:                      uv run adaptive_scvamp_1bit.py --trials-b 40
Outputs (next to this script):    adaptive_scvamp_1bit_results.npz,
                                  fig_1bit_results.pdf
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
from scipy.special import erfcx

# ----------------------------------------------------------
#  Model / experiment parameters (defaults; see argparse)
# ----------------------------------------------------------
N        = 1000
M        = 2000              # delta = 2 (one-bit oversampling)
RHO_TRUE = 0.1
SW2      = 1.0               # noise variance = FIXED scale reference
N_ITER   = 120
EM_DAMP  = 0.3

SNR_A    = 10                                   # Part A input SNR [dB]
SX_TRUE_A = 10 ** (SNR_A / 10) * SW2 / RHO_TRUE  # => rho*sx/sw2 = 10 dB
RHO0_A   = 0.30                                 # mismatched start
SX0_A    = 0.30 * SX_TRUE_A

SNR_LIST = (-10, -5, 0, 5, 10)                  # Part B input SNR sweep [dB]


# ----------------------------------------------------------
#  SC-VAMP modules (direct ports of the MATLAB local functions)
# ----------------------------------------------------------
def module_a_1bit(r_in, v_in, y, sw2):
    """Module A -- one-bit (probit) likelihood p(y|z) = Phi(y z / sw).

    Posterior moments via the inverse Mills ratio lambda = phi(eta)/Phi(eta),
    computed with erfcx for numerical stability.
    """
    ec  = 1e-10
    s   = np.sqrt(sw2 + v_in)
    eta = y * r_in / s
    lam = np.sqrt(2 / np.pi) / erfcx(-eta / np.sqrt(2))

    w_post = r_in + y * (v_in / s) * lam
    vvec   = v_in - (v_in**2 / (sw2 + v_in)) * lam * (lam + eta)
    v_post = np.mean(np.maximum(vvec, 0))

    alpha = np.clip(v_post / v_in, ec, 1 - ec)
    v_out = (alpha / (1 - alpha)) * v_in
    r_out = (w_post - alpha * r_in) / (1 - alpha)
    return r_out, v_out


def module_c_rri(r_x, v_x, r_w, v_w, U, V, m, n):
    """Module C -- LMMSE for z = A x, A = U S V' (real RRI, r=min(M,N) unit s.v.)."""
    ec = 1e-10
    r  = min(m, n)
    a  = V.T @ r_x
    b  = U.T @ r_w
    c  = v_x * v_w / (v_x + v_w)

    x_post_V       = np.zeros(n)
    x_post_V[:r]   = c * (a[:r] / v_x + b[:r] / v_w)
    x_post_V[r:]   = a[r:]
    x_post = V @ x_post_V
    z_post = U @ np.concatenate([x_post_V[:r], np.zeros(m - r)])   # = A x_post

    v_post_x = (r * c + (n - r) * v_x) / n
    v_post_w = r * c / m
    alpha_x  = np.clip(v_post_x / v_x, ec, 1 - ec)
    alpha_w  = np.clip(v_post_w / v_w, ec, 1 - ec)

    r_out_x = (x_post - alpha_x * r_x) / (1 - alpha_x)
    v_out_x = (alpha_x / (1 - alpha_x)) * v_x
    r_out_w = (z_post - alpha_w * r_w) / (1 - alpha_w)
    v_out_w = (alpha_w / (1 - alpha_w)) * v_w
    return r_out_x, v_out_x, r_out_w, v_out_w


def module_b(r_in, v_in, rho, sx):
    """Module B -- real BG denoiser; returns EM sufficient statistics."""
    ec    = 1e-10
    p0    = (1 - rho) / np.sqrt(2 * np.pi * v_in) * np.exp(-r_in**2 / (2 * v_in))
    p1    = rho / np.sqrt(2 * np.pi * (sx + v_in)) * np.exp(-r_in**2 / (2 * (sx + v_in)))
    gamma = p1 / (p0 + p1)

    scale  = sx / (sx + v_in)
    mu     = scale * r_in
    nu     = sx * v_in / (sx + v_in)
    x_post = gamma * mu

    alpha = scale * np.mean(gamma + sx * r_in**2 * p0 * p1
                            / v_in / (sx + v_in) / (p0 + p1) ** 2)
    alpha = np.clip(alpha, ec, 1 - ec)
    v_out = (alpha / (1 - alpha)) * v_in
    r_out = (x_post - alpha * r_in) / (1 - alpha)
    return r_out, v_out, x_post, gamma, mu, nu


def run_1bit(y, U, V, x_true, rho, sx, sw2, do_em, em_damp, n_iter):
    """Three-module SC-VAMP for one-bit CS; per-module EM on (rho, sx) if do_em."""
    m, n = U.shape[0], V.shape[0]
    sig_pow = np.mean(x_true**2)
    if sig_pow == 0:
        sig_pow = 1.0

    r_x = np.zeros(n)
    v_x = rho * sx
    r_w, v_w = module_a_1bit(np.zeros(m), rho * sx, y, sw2)   # warm-up

    nmse     = np.zeros(n_iter)
    par_hist = np.zeros((n_iter, 2))

    for t in range(n_iter):
        par_hist[t] = (rho, sx)

        # Module C: LMMSE coupling z = A x (RRI structure)
        r_out_x, v_out_x, r_out_w, v_out_w = module_c_rri(r_x, v_x, r_w, v_w, U, V, m, n)

        # Module B: real BG denoiser (returns EM moments)
        r_x, v_x, x_post_b, gamma, mu, nu = module_b(r_out_x, v_out_x, rho, sx)

        # Module A: one-bit (probit) likelihood
        r_w, v_w = module_a_1bit(r_out_w, v_out_w, y, sw2)

        nmse[t] = np.mean((x_true - x_post_b) ** 2) / sig_pow

        # EM self-calibration: only (rho, sx); sw2 fixed (scale reference)
        if do_em:
            rho = (1 - em_damp) * rho + em_damp * np.mean(gamma)
            sx  = (1 - em_damp) * sx + em_damp * (
                np.sum(gamma * (mu**2 + nu)) / max(np.sum(gamma), np.finfo(float).tiny))
            rho = min(max(rho, 1e-3), 0.80)
            sx  = min(max(sx, 1e-4), 1e5)

    return nmse, par_hist


def gen_1bit(rng, n, m, rho, sx, sw2):
    """BG signal, RRI factors (U, V), and one-bit measurements."""
    x = (rng.random(n) < rho) * np.sqrt(sx) * rng.standard_normal(n)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    rmin = min(m, n)
    Vx = V.T @ x
    z  = U @ np.concatenate([Vx[:rmin], np.zeros(m - rmin)])
    y  = np.sign(z + np.sqrt(sw2) * rng.standard_normal(m))
    y[y == 0] = 1
    return y, U, V


def geostat(v):
    """Geometric mean and +/-1 sigma band in the log10 domain (log-scale plots),
    matching the linear script so both figures use the same error-bar definition."""
    l = np.log10(np.maximum(np.asarray(v).ravel(), np.finfo(float).tiny))
    mu, sd = np.mean(l), np.std(l, ddof=1)
    return 10**mu, 10**(mu - sd), 10**(mu + sd)


# ----------------------------------------------------------
#  Parallel workers (top-level for pickling)
# ----------------------------------------------------------
_G = {}


def _init_worker(U, V):
    _G["U"], _G["V"] = U, V


def _trial_part_a(seed):
    rng = np.random.default_rng(seed)
    y, U, V = gen_1bit(rng, N, M, RHO_TRUE, SX_TRUE_A, SW2)
    _, ph = run_1bit(y, U, V, np.zeros(N), RHO0_A, SX0_A, SW2, True, EM_DAMP, N_ITER)
    return ph / np.array([RHO_TRUE, SX_TRUE_A])


def _trial_part_b(arg):
    seed, snr_db = arg
    rng = np.random.default_rng(seed)
    U, V = _G["U"], _G["V"]
    rmin = min(M, N)
    sx_true = 10 ** (snr_db / 10) * SW2 / RHO_TRUE

    x  = (rng.random(N) < RHO_TRUE) * np.sqrt(sx_true) * rng.standard_normal(N)
    Vx = V.T @ x
    z  = U @ np.concatenate([Vx[:rmin], np.zeros(M - rmin)])
    y  = np.sign(z + np.sqrt(SW2) * rng.standard_normal(M))
    y[y == 0] = 1

    # random initial parameters (+/-3 dB on sx: probit is scale-sensitive);
    # adaptive and frozen SHARE the same draw
    rho0 = 0.02 + (0.5 - 0.02) * rng.random()
    sx0  = sx_true * (0.5 + (2 - 0.5) * rng.random())

    mo, _ = run_1bit(y, U, V, x, RHO_TRUE, sx_true, SW2, False, 1.0, N_ITER)
    ma, _ = run_1bit(y, U, V, x, rho0, sx0, SW2, True, EM_DAMP, N_ITER)
    mf, _ = run_1bit(y, U, V, x, rho0, sx0, SW2, False, 1.0, N_ITER)
    return mo[-1], ma[-1], mf[-1]


# ----------------------------------------------------------
#  Main
# ----------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials-a", type=int, default=50,
                    help="Part A trials (parameter recovery)")
    ap.add_argument("--trials-b", type=int, default=1000,
                    help="Part B trials per input-SNR point")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel worker processes")
    ap.add_argument("--seed", type=int, default=42, help="master RNG seed")
    args = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(__file__))
    t0 = time.time()

    ss = np.random.SeedSequence(args.seed)
    seeds_a = ss.spawn(args.trials_a)
    master  = np.random.default_rng(ss.spawn(1)[0])

    # ---- Part A: parameter recovery (fixed input SNR, fixed mismatched start) ----
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_trial_part_a, seeds_a,
                          chunksize=max(1, args.trials_a // (args.workers * 4) or 1)))
    PA = np.stack(res, axis=2)                    # (n_iter, 2, trials)
    pAm, pAs = PA.mean(axis=2), PA.std(axis=2, ddof=1)
    print(f"Part A done ({args.trials_a} trials, {time.time()-t0:.0f} s)")

    # ---- Part B: NMSE vs input SNR, randomized initial parameters ----
    U, _ = np.linalg.qr(master.standard_normal((M, M)))
    V, _ = np.linalg.qr(master.standard_normal((N, N)))

    snr_list = np.array(SNR_LIST, dtype=float)
    nmse_o = np.zeros(len(snr_list))
    la = np.zeros((len(snr_list), 3))             # cols [m lo hi]
    lf = np.zeros((len(snr_list), 3))

    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=_init_worker, initargs=(U, V)) as ex:
        for s, snr_db in enumerate(snr_list):
            seeds = ss.spawn(args.trials_b)
            res = np.array(list(ex.map(
                _trial_part_b, [(sd, snr_db) for sd in seeds],
                chunksize=max(1, args.trials_b // (args.workers * 4) or 1))))
            to, ta, tf = res[:, 0], res[:, 1], res[:, 2]
            nmse_o[s] = np.median(to)
            la[s] = geostat(ta)
            lf[s] = geostat(tf)
            print(f"input SNR {snr_db:3.0f} dB: oracle={nmse_o[s]:.3e}  "
                  f"adaptive={la[s,0]:.3e}  frozen={lf[s,0]:.3e}  "
                  f"({time.time()-t0:.0f} s)")

    # ---- Save results, then plot FROM THE SAVED FILE ----
    npz_path = os.path.join(out_dir, "adaptive_scvamp_1bit_results.npz")
    np.savez(npz_path,
             pAm=pAm, pAs=pAs, snr_list=snr_list, nmse_o=nmse_o,
             la_m=la[:, 0], la_lo=la[:, 1], la_hi=la[:, 2],
             lf_m=lf[:, 0], lf_lo=lf[:, 1], lf_hi=lf[:, 2],
             N=N, M=M, rho_true=RHO_TRUE, sw2=SW2, snr_A=SNR_A,
             n_iter=N_ITER, em_damp=EM_DAMP,
             n_trials_A=args.trials_a, n_trials_B=args.trials_b, seed=args.seed)
    print(f"Saved {npz_path}")

    plot_results(npz_path, os.path.join(out_dir, "fig_1bit_results.pdf"))
    print(f"Total {time.time()-t0:.0f} s")


def plot_results(npz_path, pdf_path):
    """Redraw the combined 1x2 figure from the stored .npz (no recomputation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path)
    n_iter = int(d["n_iter"])
    it = np.arange(1, n_iter + 1)
    cc = [(0.0, 0.4470, 0.7410), (0.8500, 0.3250, 0.0980)]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(18 / 2.54, 6.6 / 2.54), constrained_layout=True)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=15)

    # ---- (c) parameter recovery ----
    pAm, pAs = d["pAm"], d["pAs"]
    for col, lab in ((0, r"$\rho$"), (1, r"$\sigma_x^2$")):
        ax1.fill_between(it, pAm[:, col] - pAs[:, col], pAm[:, col] + pAs[:, col],
                         color=cc[col], alpha=0.12, linewidth=0)
        ax1.plot(it, pAm[:, col], "-", color=cc[col], lw=2.2, label=lab)
    ax1.axhline(1, color="k", ls=":", lw=0.8)
    ax1.set_xlabel("iteration", fontsize=17)
    ax1.set_ylabel("estimate / true value", fontsize=15)
    ax1.set_xlim(1, n_iter)
    ax1.set_ylim(0, 3.2)
    ax1.legend(fontsize=13, loc="upper right")
    ax1.grid(True, alpha=0.4)
    ax1.set_title("(c)", fontsize=16)

    # ---- (d) NMSE vs input SNR ----
    snr = d["snr_list"]
    ax2.errorbar(snr, d["lf_m"], yerr=[d["lf_m"] - d["lf_lo"], d["lf_hi"] - d["lf_m"]],
                 fmt="s--", color="r", lw=2, ms=7, capsize=3, label="frozen")
    ax2.errorbar(snr, d["la_m"], yerr=[d["la_m"] - d["la_lo"], d["la_hi"] - d["la_m"]],
                 fmt="^-", color="b", lw=2, ms=7, capsize=3, label="adaptive")
    ax2.plot(snr, d["nmse_o"], "o-", color="k", lw=2, ms=7, label="oracle")
    ax2.set_yscale("log")
    ax2.set_xlabel("input SNR [dB]", fontsize=17)
    ax2.set_ylabel("NMSE", fontsize=17)
    ax2.set_xlim(-11, 11)
    ax2.set_ylim(4e-2, 1.3)
    ax2.legend(fontsize=12, loc="lower left")
    ax2.grid(True, which="both", alpha=0.4)
    ax2.set_title("(d)", fontsize=16)

    fig.savefig(pdf_path)
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
