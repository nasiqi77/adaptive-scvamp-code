%% test_adaptive_scvamp_1bit_all.m
%  One-bit CS  y = sign(A x + w),  A RRI (delta = M/N = 2),  x ~ BG,  sw2 = 1
%  (scale reference; only (rho, sigma_x^2) identifiable and tuned).  Combined
%  1x2 result figure:
%    (left)  hyperparameter estimates vs iteration, fixed mismatched start,
%            mean of n_trials_A trials with +/-1 sigma band;
%    (right) converged NMSE vs premix SNR with RANDOMIZED initial parameters,
%            median +/- quartile whiskers for adaptive and frozen-parameter
%            SC-VAMP; oracle (true params) reference.

clear; clc;
rng(42);

%% ---------------------------------------------------------
%  1. Parameters
%% ---------------------------------------------------------
N        = 1000;
M        = 2000;              % delta = 2 (one-bit oversampling)
rho_true = 0.1;
sw2      = 1.0;               % noise variance = FIXED scale reference
n_iter   = 120;
em_damp  = 0.3;

%% ---------------------------------------------------------
%  2. Part A: parameter recovery (fixed premix SNR, fixed mismatched start)
%% ---------------------------------------------------------
snr_A      = 10;                                    % premix SNR [dB]
sx_true_A  = 10^(snr_A/10) * sw2 / rho_true;        % => rho*sx/sw2 = 10 dB
n_trials_A = 50;
rho0_A     = 0.30;                                  % mismatched start
sx0_A      = 0.30 * sx_true_A;

PA = zeros(n_iter, 2, n_trials_A);                  % [rho sx] / truth

for tr = 1:n_trials_A
    [y, U, V] = gen_1bit(N, M, rho_true, sx_true_A, sw2);

    [~, ph] = run_1bit(y, U, V, zeros(N,1), rho0_A, sx0_A, sw2, true, em_damp, n_iter);

    PA(:,1,tr) = ph(:,1) / rho_true;
    PA(:,2,tr) = ph(:,2) / sx_true_A;
end

pAm = mean(PA, 3);
pAs = std(PA, 0, 3);

%% ---------------------------------------------------------
%  3. Part B: NMSE vs premix SNR, randomized initial parameters
%% ---------------------------------------------------------
snr_list   = -10:5:10;
n_trials_B = 40;

[U, ~] = qr(randn(M, M));
[V, ~] = qr(randn(N, N));
rmin   = min(M, N);

nmse_o = zeros(size(snr_list));
la_m   = zeros(size(snr_list));
la_lo  = la_m;
la_hi  = la_m;
lf_m   = zeros(size(snr_list));
lf_lo  = lf_m;
lf_hi  = lf_m;

for s = 1:numel(snr_list)
    sx_true = 10^(snr_list(s)/10) * sw2 / rho_true;
    to = zeros(n_trials_B, 1);
    ta = to;
    tf = to;

    for tr = 1:n_trials_B
        x  = (rand(N,1) < rho_true) .* sqrt(sx_true) .* randn(N,1);
        Vx = V' * x;
        z  = U * [Vx(1:rmin); zeros(M-rmin,1)];
        y  = sign(z + sqrt(sw2) * randn(M,1));
        y(y==0) = 1;
        sp = mean(x.^2);

        % random initial parameters (+/-3 dB on sx: probit is scale-sensitive);
        % adaptive and frozen SHARE the same draw in each trial
        rho0 = 0.02 + (0.5 - 0.02) * rand;
        sx0  = sx_true * (0.5 + (2 - 0.5) * rand);

        mo = run_1bit(y, U, V, x, rho_true, sx_true, sw2, false, 1.0, n_iter);
        ma = run_1bit(y, U, V, x, rho0, sx0, sw2, true, em_damp, n_iter);
        mf = run_1bit(y, U, V, x, rho0, sx0, sw2, false, 1.0, n_iter);

        to(tr) = mo(end);
        ta(tr) = ma(end);
        tf(tr) = mf(end);
    end

    nmse_o(s) = median(to);
    [la_m(s), la_lo(s), la_hi(s)] = geostat(ta);
    [lf_m(s), lf_lo(s), lf_hi(s)] = geostat(tf);
    fprintf('premix SNR %2d dB: oracle=%.3e  adaptive=%.3e  frozen=%.3e\n', ...
            snr_list(s), nmse_o(s), la_m(s), lf_m(s));
end

%% ---------------------------------------------------------
%  4. Combined 1x2 figure
%% ---------------------------------------------------------
out_dir = fileparts(mfilename('fullpath'));
fig = figure('Units', 'centimeters', 'Position', [2 2 18 6.6]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
cc = lines(3);
it = (1:n_iter)';

% ---- (c) parameter recovery ----
nexttile; hold on;
fill([it; flipud(it)], [pAm(:,1)-pAs(:,1); flipud(pAm(:,1)+pAs(:,1))], cc(1,:), ...
     'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([it; flipud(it)], [pAm(:,2)-pAs(:,2); flipud(pAm(:,2)+pAs(:,2))], cc(2,:), ...
     'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
plot(it, pAm(:,1), '-', 'Color', cc(1,:), 'LineWidth', 2.2, 'DisplayName', '\rho');
plot(it, pAm(:,2), '-', 'Color', cc(2,:), 'LineWidth', 2.2, 'DisplayName', '\sigma_x^2');
yline(1, 'k:', 'HandleVisibility', 'off');
set(gca, 'FontSize', 15);
xlabel('iteration', 'FontSize', 17);
ylabel('estimate / true value', 'FontSize', 17);
legend('FontSize', 13, 'Location', 'northeast');
grid on; box on;
xlim([1 n_iter]);
ylim([0 3.2]);
title('(c)', 'FontSize', 16, 'FontWeight', 'normal');

% ---- (d) NMSE vs premix SNR ----
nexttile;
errorbar(snr_list, lf_m, lf_m - lf_lo, lf_hi - lf_m, 'r--s', ...
         'LineWidth', 2, 'MarkerSize', 7, 'CapSize', 5, 'DisplayName', 'frozen');
hold on;
errorbar(snr_list, la_m, la_m - la_lo, la_hi - la_m, 'b-^', ...
         'LineWidth', 2, 'MarkerSize', 7, 'CapSize', 5, 'DisplayName', 'adaptive');
plot(snr_list, nmse_o, 'k-o', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'oracle');
set(gca, 'YScale', 'log', 'FontSize', 15);
xlabel('premix SNR [dB]', 'FontSize', 17);
ylabel('NMSE', 'FontSize', 17);
xlim([-11 11]);
ylim([2e-2 1.3]);
legend('FontSize', 12, 'Location', 'south', 'Orientation', 'horizontal', 'NumColumns', 3);
grid on; box on;
title('(d)', 'FontSize', 16, 'FontWeight', 'normal');

exportgraphics(fig, fullfile(out_dir, 'fig_1bit_results.pdf'), 'ContentType', 'vector');
save(fullfile(out_dir, 'test_adaptive_scvamp_1bit_all_results.mat'), ...
     'pAm', 'pAs', 'snr_list', 'nmse_o', ...
     'la_m', 'la_lo', 'la_hi', 'lf_m', 'lf_lo', 'lf_hi', ...
     'N', 'M', 'rho_true', 'sw2', 'snr_A', 'n_iter', 'n_trials_A', 'n_trials_B');
fprintf('Saved fig_1bit_results.pdf\n');

%% ==========================================================
%%  Local Functions
%% ==========================================================

function [y, U, V] = gen_1bit(N, M, rho, sx, sw2)
% Generate a BG signal, RRI factors (U, V), and one-bit measurements.
    x = (rand(N,1) < rho) .* sqrt(sx) .* randn(N,1);
    [U, ~] = qr(randn(M, M));
    [V, ~] = qr(randn(N, N));
    rmin = min(M, N);
    Vx = V' * x;
    z  = U * [Vx(1:rmin); zeros(M-rmin,1)];
    y  = sign(z + sqrt(sw2) * randn(M,1));
    y(y==0) = 1;
end

function [m, lo, hi] = geostat(v)
% Robust statistic: median with 25th/75th-percentile whiskers (toolbox-free).
    vs = sort(v(:));
    n  = numel(vs);
    m  = median(vs);
    lo = vs(max(1, round(0.25*n)));
    hi = vs(min(n, round(0.75*n)));
end

function [nmse, par_hist] = run_1bit(y, U, V, x_true, rho, sx, sw2, do_em, em_damp, n_iter)
% Three-module SC-VAMP for one-bit CS; per-module EM on (rho, sx) if do_em.
    M = size(U, 1);
    N = size(V, 1);
    sig_pow = mean(x_true.^2);
    if sig_pow == 0, sig_pow = 1; end

    r_x = zeros(N, 1);
    v_x = rho * sx;
    [r_w, v_w] = module_a_1bit(zeros(M,1), rho*sx, y, sw2);   % warm-up

    nmse     = zeros(n_iter, 1);
    par_hist = zeros(n_iter, 2);

    for t = 1:n_iter
        par_hist(t,:) = [rho, sx];

        % Module C: LMMSE coupling z = A x (RRI structure)
        [r_out_x, v_out_x, r_out_w, v_out_w] = module_c_rri(r_x, v_x, r_w, v_w, U, V, M, N);

        % Module B: real BG denoiser (returns EM moments)
        [r_x, v_x, x_post_b, post] = module_b(r_out_x, v_out_x, rho, sx);

        % Module A: one-bit (probit) likelihood
        [r_w, v_w] = module_a_1bit(r_out_w, v_out_w, y, sw2);

        nmse(t) = mean((x_true - x_post_b).^2) / sig_pow;

        % EM self-calibration: only (rho, sx); sw2 fixed (scale reference)
        if do_em
            rho = (1 - em_damp) * rho + em_damp * mean(post.gamma);
            sx  = (1 - em_damp) * sx  + ...
                  em_damp * sum(post.gamma .* (post.mu.^2 + post.nu)) / max(sum(post.gamma), eps);
            rho = min(max(rho, 1e-3), 0.80);
            sx  = min(max(sx, 1e-4), 1e5);
        end
    end
end

function [r_out, v_out] = module_a_1bit(r_in, v_in, y, sw2)
% Module A -- one-bit (probit) likelihood p(y|z) = Phi(y z / sw), z ~ N(r_in, v_in).
%   Posterior moments via the inverse Mills ratio lambda = phi(eta)/Phi(eta),
%   computed with erfcx for numerical stability.
    ec  = 1e-10;
    s   = sqrt(sw2 + v_in);
    eta = y .* r_in ./ s;
    lam = sqrt(2/pi) ./ erfcx(-eta ./ sqrt(2));

    w_post = r_in + y .* (v_in ./ s) .* lam;
    vvec   = v_in - (v_in.^2 ./ (sw2 + v_in)) .* lam .* (lam + eta);
    v_post = mean(max(vvec, 0));

    alpha = max(ec, min(1 - ec, v_post / v_in));
    v_out = (alpha / (1 - alpha)) * v_in;
    r_out = (w_post - alpha * r_in) / (1 - alpha);
end

function [r_out_x, v_out_x, r_out_w, v_out_w] = module_c_rri(r_x, v_x, r_w, v_w, U, V, M, N)
% Module C -- LMMSE for z = A x, A = U S V' (real RRI, r = min(M,N) unit s.v.).
    ec = 1e-10;
    r  = min(M, N);
    a  = V' * r_x;
    b  = U' * r_w;
    c  = v_x * v_w / (v_x + v_w);

    x_post_V        = zeros(N, 1);
    x_post_V(1:r)   = c * (a(1:r)/v_x + b(1:r)/v_w);
    x_post_V(r+1:N) = a(r+1:N);
    x_post = V * x_post_V;
    z_post = U * [x_post_V(1:r); zeros(M-r,1)];      % = A x_post

    v_post_x = (r*c + (N-r)*v_x) / N;
    v_post_w = r*c / M;
    alpha_x  = max(ec, min(1 - ec, v_post_x / v_x));
    alpha_w  = max(ec, min(1 - ec, v_post_w / v_w));

    r_out_x = (x_post - alpha_x * r_x) / (1 - alpha_x);
    v_out_x = (alpha_x / (1 - alpha_x)) * v_x;
    r_out_w = (z_post - alpha_w * r_w) / (1 - alpha_w);
    v_out_w = (alpha_w / (1 - alpha_w)) * v_w;
end

function [r_out, v_out, x_post, post] = module_b(r_in, v_in, rho, sx)
% Module B -- real BG denoiser; returns EM sufficient statistics in post.
    ec    = 1e-10;
    p0    = (1 - rho) ./ sqrt(2*pi*v_in)      .* exp(-r_in.^2 / (2*v_in));
    p1    = rho       ./ sqrt(2*pi*(sx+v_in)) .* exp(-r_in.^2 / (2*(sx+v_in)));
    gamma = p1 ./ (p0 + p1);

    scale  = sx / (sx + v_in);
    mu     = scale * r_in;
    nu     = sx * v_in / (sx + v_in);
    x_post = gamma .* mu;

    alpha = scale * mean(gamma + sx .* r_in.^2 .* p0 .* p1 / v_in / (sx + v_in) ./ (p0 + p1).^2);
    alpha = max(ec, min(1 - ec, alpha));
    v_out = (alpha / (1 - alpha)) * v_in;
    r_out = (x_post - alpha * r_in) / (1 - alpha);

    post.gamma = gamma;
    post.mu    = mu;
    post.nu    = nu;
end
