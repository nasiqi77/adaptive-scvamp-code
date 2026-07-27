%% test_adaptive_scvamp_linear.m
%  Linear Bernoulli-Gaussian CS, combined 1x2 result figure:
%    (left)  hyperparameter estimates vs iteration, fixed mismatched start,
%            mean of n_trials_A trials with +/-1 sigma band (adaptive, b=1 & 0.5);
%    (right) converged NMSE vs SNR with RANDOMIZED initial parameters per trial,
%            mean +/- std error bars (geometric, log-domain) for adaptive and
%            frozen-parameter SC-VAMP; oracle (true params) reference.
%
%  Each module self-tunes its own factor (Module B -> (rho, sigma_x^2),
%  Module A -> nv) by a per-module EM M-step.

clear; clc;
rng(42);

%% ---------------------------------------------------------
%  1. Parameters
%% ---------------------------------------------------------
N        = 2000;
M        = 1000;
rho_true = 0.1;
sx_true  = 1.0;
n_iter   = 25;

%% ---------------------------------------------------------
%  2. Part A: parameter recovery (fixed SNR, fixed mismatched start)
%% ---------------------------------------------------------
snr_A      = 20;
n_trials_A = 50;
rho0_A     = 0.30;               % mismatched start: rho at 3x truth
sx0_A      = 0.50;               %                   sx  at 0.5x truth
nvsc0_A    = 4.0;                %                   nv  at 4x truth

P1  = zeros(n_iter, 3, n_trials_A);   % normalized params (est/truth), beta=1; cols [nv rho sx]
P05 = zeros(n_iter, 3, n_trials_A);   % beta=0.5

for tr = 1:n_trials_A
    [x, A, y, nv] = gen_linear(N, M, rho_true, sx_true, snr_A);

    [~, p1]  = run_scvamp(y, A, x, rho0_A, sx0_A, nvsc0_A*nv, true, 1.0, n_iter);
    [~, p05] = run_scvamp(y, A, x, rho0_A, sx0_A, nvsc0_A*nv, true, 0.5, n_iter);

    P1(:,1,tr)  = p1(:,1)  / nv;
    P1(:,2,tr)  = p1(:,2)  / rho_true;
    P1(:,3,tr)  = p1(:,3)  / sx_true;
    P05(:,1,tr) = p05(:,1) / nv;
    P05(:,2,tr) = p05(:,2) / rho_true;
    P05(:,3,tr) = p05(:,3) / sx_true;
end

p1m  = mean(P1, 3);
p1s  = std(P1, 0, 3);
p05m = mean(P05, 3);

%% ---------------------------------------------------------
%  3. Part B: NMSE vs SNR, randomized initial parameters
%% ---------------------------------------------------------
snr_list   = 0:5:20;
n_trials_B = 30;

[U, ~] = qr(randn(M, M));
[V, ~] = qr(randn(N, N));
A      = U * [eye(M), zeros(M, N-M)] * V';          % fixed RRI matrix

nmse_o = zeros(size(snr_list));                     % oracle (median over trials)
la_m   = zeros(size(snr_list));                     % adaptive geo-mean +/- std
la_lo  = la_m;
la_hi  = la_m;
lf_m   = zeros(size(snr_list));                     % frozen   geo-mean +/- std
lf_lo  = lf_m;
lf_hi  = lf_m;

for s = 1:numel(snr_list)
    to = zeros(n_trials_B, 1);
    ta = to;
    tf = to;

    for tr = 1:n_trials_B
        x  = (rand(N,1) < rho_true) .* sqrt(sx_true) .* randn(N,1);
        yc = A * x;
        nv = var(yc) / 10^(snr_list(s)/10);
        y  = yc + sqrt(nv) * randn(M,1);
        sp = mean(x.^2);

        % random initial parameters within valid ranges (wide mismatch);
        % adaptive and frozen SHARE the same draw in each trial
        rho0 = 0.02 + (0.6 - 0.02) * rand;          % sparsity guess
        sx0  = sx_true * (0.1 + (10 - 0.1) * rand); % active-variance guess (+/-10 dB)
        nv0  = nv      * (0.1 + (10 - 0.1) * rand); % noise-variance guess  (+/-10 dB)

        mo = run_scvamp(y, A, x, rho_true, sx_true, nv, false, 1.0, n_iter);
        ma = run_scvamp(y, A, x, rho0, sx0, nv0, true, 1.0, n_iter);
        mf = run_scvamp(y, A, x, rho0, sx0, nv0, false, 1.0, n_iter);

        to(tr) = mo(end) / sp;
        ta(tr) = ma(end) / sp;
        tf(tr) = mf(end) / sp;
    end

    nmse_o(s) = median(to);
    [la_m(s), la_lo(s), la_hi(s)] = geostat(ta);
    [lf_m(s), lf_lo(s), lf_hi(s)] = geostat(tf);
    fprintf('SNR %2d dB: oracle=%.3e  adaptive=%.3e  frozen=%.3e\n', ...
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

% ---- (a) parameter recovery ----
nexttile; hold on;
fill([it; flipud(it)], [p1m(:,2)-p1s(:,2); flipud(p1m(:,2)+p1s(:,2))], cc(1,:), ...
     'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([it; flipud(it)], [p1m(:,3)-p1s(:,3); flipud(p1m(:,3)+p1s(:,3))], cc(2,:), ...
     'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
fill([it; flipud(it)], [p1m(:,1)-p1s(:,1); flipud(p1m(:,1)+p1s(:,1))], cc(3,:), ...
     'FaceAlpha', 0.12, 'EdgeColor', 'none', 'HandleVisibility', 'off');
plot(it, p1m(:,2), '-', 'Color', cc(1,:), 'LineWidth', 2.2, 'DisplayName', '\rho');
plot(it, p1m(:,3), '-', 'Color', cc(2,:), 'LineWidth', 2.2, 'DisplayName', '\sigma_x^2');
plot(it, p1m(:,1), '-', 'Color', cc(3,:), 'LineWidth', 2.2, 'DisplayName', '\sigma_w^2');
plot(it, p05m(:,2), '--', 'Color', cc(1,:), 'LineWidth', 1.4, 'HandleVisibility', 'off');
plot(it, p05m(:,3), '--', 'Color', cc(2,:), 'LineWidth', 1.4, 'HandleVisibility', 'off');
plot(it, p05m(:,1), '--', 'Color', cc(3,:), 'LineWidth', 1.4, 'HandleVisibility', 'off');
yline(1, 'k:', 'HandleVisibility', 'off');
set(gca, 'FontSize', 15);
xlabel('iteration', 'FontSize', 17);
ylabel('estimate / true value', 'FontSize', 17);
legend('FontSize', 13, 'Location', 'northeast');
grid on; box on;
xlim([1 n_iter]);
ylim([0, max(4.5, nvsc0_A + 0.5)]);
title('(a)', 'FontSize', 16, 'FontWeight', 'normal');

% ---- (b) NMSE vs SNR ----
nexttile;
errorbar(snr_list, lf_m, lf_m - lf_lo, lf_hi - lf_m, 'r--s', ...
         'LineWidth', 2, 'MarkerSize', 7, 'CapSize', 5, 'DisplayName', 'frozen');
hold on;
errorbar(snr_list, la_m, la_m - la_lo, la_hi - la_m, 'b-^', ...
         'LineWidth', 2, 'MarkerSize', 7, 'CapSize', 5, 'DisplayName', 'adaptive');
plot(snr_list, nmse_o, 'k-o', 'LineWidth', 2, 'MarkerSize', 7, 'DisplayName', 'oracle');
set(gca, 'YScale', 'log', 'FontSize', 15);
xlabel('SNR [dB]', 'FontSize', 17);
ylabel('NMSE', 'FontSize', 17);
xlim([-1 21]);
yl = ylim;
ylim([yl(1)/5, yl(2)]);
legend('FontSize', 12, 'Location', 'south', 'Orientation', 'horizontal', 'NumColumns', 3);
grid on; box on;
title('(b)', 'FontSize', 16, 'FontWeight', 'normal');

exportgraphics(fig, fullfile(out_dir, 'fig_lin_results.pdf'), 'ContentType', 'vector');
save(fullfile(out_dir, 'test_adaptive_scvamp_linear_results.mat'), ...
     'p1m', 'p1s', 'p05m', 'snr_list', 'nmse_o', ...
     'la_m', 'la_lo', 'la_hi', 'lf_m', 'lf_lo', 'lf_hi', ...
     'N', 'M', 'rho_true', 'sx_true', 'snr_A', 'n_iter', 'n_trials_A', 'n_trials_B');
fprintf('Saved fig_lin_results.pdf\n');

%% ==========================================================
%%  Local Functions
%% ==========================================================

function [x, A, y, nv] = gen_linear(N, M, rho, sx, snr_db)
% Generate a BG signal, a fixed-spectrum RRI matrix, and noisy measurements.
    x = (rand(N,1) < rho) .* sqrt(sx) .* randn(N,1);
    [U, ~] = qr(randn(M, M));
    [V, ~] = qr(randn(N, N));
    A  = U * [eye(M), zeros(M, N-M)] * V';
    yc = A * x;
    nv = var(yc) / 10^(snr_db/10);
    y  = yc + sqrt(nv) * randn(M,1);
end

function [m, lo, hi] = geostat(v)
% Geometric mean and +/-1 sigma band in the log10 domain (for log-scale plots).
    l  = log10(max(v, realmin));
    mu = mean(l);
    sd = std(l);
    m  = 10^mu;
    lo = 10^(mu - sd);
    hi = 10^(mu + sd);
end

function [nmse, par_hist] = run_scvamp(y, A, x_true, rho, sx, nv, do_em, em_damp, n_iter)
% Two-module SC-VAMP for linear BG CS; per-module EM if do_em.
    [M, N]  = size(A); %#ok<ASGLU>
    x_out_b = zeros(N, 1);
    v_out_b = rho * sx;

    nmse     = zeros(n_iter, 1);
    par_hist = zeros(n_iter, 3);

    for t = 1:n_iter
        par_hist(t,:) = [nv, rho, sx];

        [x_out_a, v_out_a, nv_hat]                    = module_a(x_out_b, v_out_b, y, A, nv);
        [x_out_b, v_out_b, x_post_b, rho_hat, sx_hat] = module_b(x_out_a, v_out_a, rho, sx);

        nmse(t) = mean((x_true - x_post_b).^2);

        if do_em
            rho = (1 - em_damp) * rho + em_damp * rho_hat;
            sx  = (1 - em_damp) * sx  + em_damp * sx_hat;
            nv  = (1 - em_damp) * nv  + em_damp * nv_hat;
            rho = min(max(rho, 1e-3), 0.80);
            sx  = min(max(sx, 1e-4), 1e2);
            nv  = min(max(nv, 1e-10), 1e2);
        end
    end
end

function [x_out, v_out, nv_hat] = module_a(x_in, v_in, y, A, nv)
% Module A -- LMMSE observation module; returns its own EM noise estimate.
    [M, N] = size(A);
    c      = v_in / (v_in + nv);
    x_post = x_in + c * (A' * (y - A * x_in));
    alpha  = max(1e-10, min(1 - 1e-10, 1 - (M / N) * c));
    v_out  = (alpha / (1 - alpha)) * v_in;
    x_out  = (x_post - alpha * x_in) / (1 - alpha);
    nv_hat = norm(y - A * x_post)^2 / M + c * nv;
end

function [x_out, v_out, x_post, rho_hat, sx_hat] = module_b(x_in, v_in, rho, sx)
% Module B -- BG denoiser; returns its own EM prior estimates.
    p0    = (1 - rho) ./ sqrt(2*pi*v_in)      .* exp(-x_in.^2 / (2*v_in));
    p1    = rho       ./ sqrt(2*pi*(sx+v_in)) .* exp(-x_in.^2 / (2*(sx+v_in)));
    gamma = p1 ./ (p0 + p1);

    scale  = sx / (sx + v_in);
    mu     = scale * x_in;
    nu     = sx * v_in / (sx + v_in);
    x_post = gamma .* mu;

    alpha = scale * mean(gamma + sx .* x_in.^2 .* p0 .* p1 / v_in / (sx + v_in) ./ (p0 + p1).^2);
    alpha = max(1e-10, min(1 - 1e-10, alpha));
    v_out = (alpha / (1 - alpha)) * v_in;
    x_out = (x_post - alpha * x_in) / (1 - alpha);

    rho_hat = mean(gamma);
    sx_hat  = sum(gamma .* (mu.^2 + nu)) / max(sum(gamma), eps);
end
