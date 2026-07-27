%% test_adaptive_vs_lasso.m
%  Adaptive SC-VAMP (self-tuned BG params) vs conventional VAMP estimators on
%  the linear model  y = A x + w,  A RRI,  x ~ Bernoulli-Gaussian.
%
%  Three VAMP baselines parameterized by the textbook LASSO regularization
%  lambda (objective  min (1/2)||y-Ax||^2 + lambda||x||_1, noise folded so the
%  denoiser uses lambda/nv):
%    - VAMP-LASSO (raw)      : soft-threshold output  = Laplace-MAP estimate;
%    - VAMP-LASSO (debiased) : x_hat + c A'(y-A x_hat), c = v_in/(v_in+nv);
%    - VAMP Laplace-MMSE     : posterior mean under the SAME Laplace prior
%                              (Gauss-Hermite), isolating MAP vs MMSE.
%  Reference lines: oracle BG-VAMP (true params) and adaptive SC-VAMP.
%
%  Decomposition:  LASSO(Laplace-MAP) -> Laplace-MMSE -> SC-VAMP(BG-MMSE)
%  separates the "MAP vs MMSE" gap from the "wrong vs right prior" gap.
%  (BG-MAP is ill-posed: the Dirac spike makes the literal MAP identically 0.)
%
%  Convention (column-wise): x_* : N x 1,  y : M x 1.

clear; clc;
rng(42);

%% ---------------------------------------------------------
%  1. Parameters
%% ---------------------------------------------------------
N         = 2000;
M         = 1000;
rho_true  = 0.1;
sx_true   = 1.0;
snr_db    = 20.0;
n_iter    = 40;

% Mismatched start for the adaptive scheme (sx2/rho/nv all unknown)
rho0      = 0.30;
sx0       = 0.50;
nv_scale0 = 4.0;
em_damp   = 1.0;

% Textbook LASSO regularization grid (objective (1/2)||y-Ax||^2 + lambda||x||_1)
lambdas   = logspace(-3, 0, 25);

%% ---------------------------------------------------------
%  2. Data
%% ---------------------------------------------------------
x_true = (rand(N,1) < rho_true) .* sqrt(sx_true) .* randn(N,1);

[U,~]  = qr(randn(M,M));
[V,~]  = qr(randn(N,N));
A      = U * [eye(M), zeros(M,N-M)] * V';     % RRI, unit singular values

y_clean = A * x_true;
nv_true = var(y_clean) / 10^(snr_db/10);
y       = y_clean + sqrt(nv_true) * randn(M,1);

nv0     = nv_scale0 * nv_true;
sig_pow = mean(x_true.^2);                    % for NMSE normalization

%% ---------------------------------------------------------
%  3. Run the schemes
%% ---------------------------------------------------------
% Oracle BG-VAMP (true params, no tuning) and adaptive SC-VAMP (self-tuned)
nmse_oracle       = run_scvamp(y, A, x_true, rho_true, sx_true, nv_true, false, 1.0,     n_iter) / sig_pow;
[nmse_adapt, par] = run_scvamp(y, A, x_true, rho0,     sx0,     nv0,     true,  em_damp, n_iter);
nmse_adapt        = nmse_adapt / sig_pow;

% VAMP baselines over the lambda grid (true noise variance)
nmse_raw = zeros(size(lambdas));
nmse_deb = zeros(size(lambdas));
nmse_lap = zeros(size(lambdas));
for k = 1:numel(lambdas)
    [xh, v1]    = run_vamp_lasso(y, A, lambdas(k), nv_true, n_iter);
    nmse_raw(k) = mean((x_true - xh).^2) / sig_pow;
    c           = v1 / (v1 + nv_true);
    xd          = xh + c * (A' * (y - A*xh));
    nmse_deb(k) = mean((x_true - xd).^2) / sig_pow;

    tmp         = run_vamp_laplace(y, A, x_true, lambdas(k), nv_true, n_iter);
    nmse_lap(k) = tmp(end) / sig_pow;
end
[braw, kraw] = min(nmse_raw);
[bdeb, ~]    = min(nmse_deb);
[blap, ~]    = min(nmse_lap);

fprintf('oracle BG-VAMP    NMSE = %.4e\n', nmse_oracle(end));
fprintf('adaptive SC-VAMP  NMSE = %.4e (final rho=%.3f sx2=%.3f nv=%.2e)\n', ...
        nmse_adapt(end), par(end,2), par(end,3), par(end,1));
fprintf('best LASSO (raw)  NMSE = %.4e at lambda=%.4f\n', braw, lambdas(kraw));
fprintf('best LASSO (deb)  NMSE = %.4e\n', bdeb);
fprintf('best Laplace-MMSE NMSE = %.4e\n', blap);

%% ---------------------------------------------------------
%  4. Plot
%% ---------------------------------------------------------
out_dir = fileparts(mfilename('fullpath'));
figure;
loglog(lambdas, nmse_raw, 'b.-',  'LineWidth', 1.4, 'MarkerSize', 12, ...
       'DisplayName', 'VAMP-LASSO (Laplace-MAP)'); hold on;
loglog(lambdas, nmse_deb, 'c.--', 'LineWidth', 1.4, 'MarkerSize', 12, ...
       'DisplayName', 'VAMP-LASSO (debiased)');
loglog(lambdas, nmse_lap, 'g.-',  'LineWidth', 1.4, 'MarkerSize', 12, ...
       'DisplayName', 'VAMP Laplace-MMSE');
yline(nmse_oracle(end), 'k-',  'LineWidth', 1.8, 'DisplayName', 'oracle BG-VAMP (true params)');
yline(nmse_adapt(end),  'r--', 'LineWidth', 1.8, 'DisplayName', 'adaptive SC-VAMP (self-tuned)');
xlabel('LASSO regularization \lambda', 'FontSize', 14);
ylabel('NMSE', 'FontSize', 14);
legend('FontSize', 10, 'Location', 'northwest'); grid on;
title('Adaptive SC-VAMP vs VAMP baselines (y = Ax + w, BG)', 'FontSize', 12);
saveas(gcf, fullfile(out_dir, 'test_adaptive_vs_lasso.pdf'));

save(fullfile(out_dir, 'test_adaptive_vs_lasso_results.mat'), ...
     'lambdas', 'nmse_raw', 'nmse_deb', 'nmse_lap', 'nmse_oracle', 'nmse_adapt', ...
     'par', 'rho_true', 'sx_true', 'nv_true', 'n_iter');
fprintf('Figure and results saved.\n');

%% ==========================================================
%%  Local Functions
%% ==========================================================

function [nmse, par_hist] = run_scvamp(y, A, x_true, rho, sx, nv, do_em, em_damp, n_iter)
% Two-module SC-VAMP (BG denoiser) with optional per-module EM self-tuning
%   (Module B -> (rho, sigma_x^2), Module A -> nv; OJSP eq. (7) tilts).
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
            rho = (1-em_damp)*rho + em_damp*rho_hat;
            sx  = (1-em_damp)*sx  + em_damp*sx_hat;
            nv  = (1-em_damp)*nv  + em_damp*nv_hat;
            rho = min(max(rho, 1e-3), 0.80);
            sx  = min(max(sx,  1e-4), 1e2);
            nv  = min(max(nv,  1e-10), 1e2);
        end
    end
    pause(1);
end

function [x_hat, v1] = run_vamp_lasso(y, A, lambda_std, nv, n_iter)
% VAMP solving textbook LASSO  min (1/2)||y-Ax||^2 + lambda_std ||x||_1.
% module_a uses noise nv, so the denoiser threshold uses lambda_w = lambda_std/nv.
    [~, N]  = size(A);
    lam_w   = lambda_std / nv;
    x_out_b = zeros(N, 1);
    v_out_b = 1.0;
    x_hat   = x_out_b;  v1 = v_out_b;
    for t = 1:n_iter
        [x_out_a, v_out_a]           = module_a(x_out_b, v_out_b, y, A, nv);
        [x_out_b, v_out_b, x_post_b] = module_b_lasso(x_out_a, v_out_a, lam_w);
        x_hat = x_post_b;  v1 = v_out_a;
    end
end

function nmse = run_vamp_laplace(y, A, x_true, lambda_std, nv, n_iter)
% VAMP with the Laplace-MMSE denoiser (posterior mean under prior exp(-lam_w|x|),
% same prior as LASSO, lam_w = lambda_std/nv).
    [~, N]  = size(A);
    lam_w   = lambda_std / nv;
    x_out_b = zeros(N, 1);
    v_out_b = 1.0;
    nmse = zeros(n_iter, 1);
    for t = 1:n_iter
        [x_out_a, v_out_a]           = module_a(x_out_b, v_out_b, y, A, nv);
        [x_out_b, v_out_b, x_post_b] = module_b_laplace(x_out_a, v_out_a, lam_w);
        nmse(t) = mean((x_true - x_post_b).^2);
    end
end

function [x_out, v_out, nv_hat] = module_a(x_in, v_in, y, A, nv)
% Module A (likelihood) — linear Gaussian, analytical Onsager for RRI A.
% Per-module noise M-step: nv_hat = ||y - A x_post||^2/M + c*nv.
    [M, N] = size(A);
    c      = v_in / (v_in + nv);
    x_post = x_in + c * (A' * (y - A * x_in));
    alpha  = 1 - (M / N) * c;
    alpha  = max(1e-10, min(1 - 1e-10, alpha));
    v_out  = (alpha / (1 - alpha)) * v_in;
    x_out  = (x_post - alpha * x_in) / (1 - alpha);
    nv_hat = norm(y - A * x_post)^2 / M + c * nv;
end

function [x_out, v_out, x_post, rho_hat, sx_hat] = module_b(x_in, v_in, rho, sx)
% Module B (denoiser) — BG prior, analytical Jacobian Onsager; per-module M-step.
    p0    = (1 - rho) ./ sqrt(2*pi*v_in)      .* exp(-x_in.^2 / (2*v_in));
    p1    = rho       ./ sqrt(2*pi*(sx+v_in)) .* exp(-x_in.^2 / (2*(sx+v_in)));
    gamma = p1 ./ (p0 + p1);
    scale  = sx / (sx + v_in);
    mu     = scale * x_in;
    nu     = sx * v_in / (sx + v_in);
    x_post = gamma .* mu;
    alpha  = scale * mean(gamma + sx .* x_in.^2 .* p0 .* p1 / v_in / (sx + v_in) ./ (p0 + p1).^2);
    alpha  = max(1e-10, min(1 - 1e-10, alpha));
    v_out  = (alpha / (1 - alpha)) * v_in;
    x_out  = (x_post - alpha * x_in) / (1 - alpha);
    rho_hat = mean(gamma);
    sx_hat  = sum(gamma .* (mu.^2 + nu)) / max(sum(gamma), eps);
end

function [x_out, v_out, x_post] = module_b_lasso(x_in, v_in, lam_w)
% LASSO proximal (Laplace-MAP) denoiser: soft-threshold, tau = lam_w*v_in.
    tau    = lam_w * v_in;
    x_post = sign(x_in) .* max(abs(x_in) - tau, 0);
    alpha  = mean(abs(x_in) > tau);
    alpha  = max(1e-10, min(1 - 1e-10, alpha));
    v_out  = (alpha / (1 - alpha)) * v_in;
    x_out  = (x_post - alpha * x_in) / (1 - alpha);
end

function [x_out, v_out, x_post] = module_b_laplace(x_in, v_in, lam_w)
% Laplace-MMSE denoiser: posterior mean under prior exp(-lam_w|x|) for
% pseudo-obs x_in ~ N(x, v_in), in closed form (two truncated Gaussians).
% Onsager from the mean Jacobian d x_post / d r via central finite difference.
    x_post = laplace_postmean(x_in,     v_in, lam_w);
    h      = 1e-4;
    dp     = laplace_postmean(x_in + h, v_in, lam_w);
    dm     = laplace_postmean(x_in - h, v_in, lam_w);
    alpha  = mean((dp - dm) / (2*h));             % mean d x_post/d r = v_post/v_in
    alpha  = max(1e-10, min(1 - 1e-10, alpha));
    v_out  = (alpha / (1 - alpha)) * v_in;
    x_out  = (x_post - alpha * x_in) / (1 - alpha);
end

function E = laplace_postmean(r, v, lam)
% E[x | r] under prior exp(-lam|x|), pseudo-obs r ~ N(x, v).  Closed form:
% posterior is a mixture of two truncated Gaussians (x>0 and x<0).
    s2  = sqrt(2);
    s   = sqrt(v);
    mp  = r - lam*v;   mn = r + lam*v;
    lap = -lam.*r + logncdf(mp/s);                 % x>0 branch log-weight
    lan =  lam.*r + logncdf(-mn/s);                % x<0 branch log-weight
    mx  = max(lap, lan);
    ap  = exp(lap - mx);   an = exp(lan - mx);   Z = ap + an;
    Ep  = mp + s .* (sqrt(2/pi) ./ erfcx(-(mp/s)/s2));   % E[X|X>0], N(mp,v)
    En  = mn - s .* (sqrt(2/pi) ./ erfcx( (mn/s)/s2));   % E[X|X<0], N(mn,v)
    E   = (ap .* Ep + an .* En) ./ Z;
end

function lp = logncdf(z)
% Stable log Phi(z): erfc branch for z>=0, erfcx branch for z<0.
    lp       = zeros(size(z));
    pos      = z >= 0;
    lp(pos)  = log(0.5 * erfc(-z(pos) / sqrt(2)));            % erfc(<=0) in [1,2]
    zn       = z(~pos);
    lp(~pos) = log(0.5) + log(erfcx(-zn / sqrt(2))) - zn.^2/2; % erfcx(>0) in (0,1]
end
