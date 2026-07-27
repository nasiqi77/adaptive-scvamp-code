%% test_adaptive_scvamp_damping.m
%  Effect of EM-update damping (beta) on adaptive SC-VAMP.
%  Same data/model as test_adaptive_scvamp_em.m; sweeps beta and records the
%  MSE and the noise-variance estimate trajectories to see whether the
%  undamped (beta=1) self-calibration oscillates.

clear; clc;
rng(42);

N=2000; M=1000; rho_true=0.1; sx_true=1.0; snr_db=20.0; n_iter=60;
rho0=0.30; sx0=0.50; nv_scale0=4.0;
betas = [1.0, 0.7, 0.5, 0.3];

x_true = (rand(N,1) < rho_true) .* sqrt(sx_true) .* randn(N,1);
[U,~]=qr(randn(M,M)); [V,~]=qr(randn(N,N));
A = U*[eye(M), zeros(M,N-M)]*V';
y_clean = A*x_true;
nv_true = var(y_clean)/10^(snr_db/10);
y = y_clean + sqrt(nv_true)*randn(M,1);
nv0 = nv_scale0*nv_true;

mse_all = zeros(n_iter, numel(betas));
nv_all  = zeros(n_iter, numel(betas));
for b = 1:numel(betas)
    [mse_all(:,b), par] = run_scvamp(y,A,x_true,rho0,sx0,nv0,true,betas(b),n_iter);
    nv_all(:,b) = par(:,1);
    osc = oscillation_metric(mse_all(:,b));
    fprintf('beta=%.1f : final MSE=%.4e, late-iter osc=%.2e %s\n', ...
            betas(b), mse_all(end,b), osc, ternary(osc>0.05,'(OSCILLATES)',''));
end

out_dir = fileparts(mfilename('fullpath'));
figure('Position',[100 100 900 380]);
subplot(1,2,1);
for b=1:numel(betas)
    semilogy(1:n_iter, mse_all(:,b), 'LineWidth',1.4, ...
             'DisplayName',sprintf('\\beta=%.1f',betas(b))); hold on;
end
xlabel('Iteration'); ylabel('MSE'); grid on; legend('Location','northeast');
title('MSE vs iteration');
subplot(1,2,2);
for b=1:numel(betas)
    plot(1:n_iter, nv_all(:,b)/nv_true, 'LineWidth',1.4, ...
         'DisplayName',sprintf('\\beta=%.1f',betas(b))); hold on;
end
yline(1,'k--','HandleVisibility','off');
xlabel('Iteration'); ylabel('\sigma_w^2 estimate / true'); grid on;
legend('Location','northeast'); title('Noise-variance estimate');
saveas(gcf, fullfile(out_dir,'test_adaptive_scvamp_damping.pdf'));
fprintf('Figure saved.\n');

%% ---- local functions ----
function [mse, par_hist] = run_scvamp(y,A,x_true,rho,sx,nv,do_em,em_damp,n_iter)
    [M,N]=size(A); coln2=sum(A.^2,1)';
    x_out_b=zeros(N,1); v_out_b=rho*sx;
    mse=zeros(n_iter,1); par_hist=zeros(n_iter,3);
    for t=1:n_iter
        par_hist(t,:)=[nv,rho,sx];
        [x_out_a,v_out_a]=module_a(x_out_b,v_out_b,y,A,nv);
        [x_out_b,v_out_b,x_post_b,post]=module_b(x_out_a,v_out_a,rho,sx);
        mse(t)=mean((x_true-x_post_b).^2);
        if do_em
            rho_new=mean(post.gamma);
            sx_new=sum(post.gamma.*(post.mu.^2+post.nu))/max(sum(post.gamma),eps);
            nv_new=(norm(y-A*x_post_b)^2 + coln2'*post.vvec)/M;
            rho=(1-em_damp)*rho+em_damp*rho_new;
            sx =(1-em_damp)*sx +em_damp*sx_new;
            nv =(1-em_damp)*nv +em_damp*nv_new;
            rho=min(max(rho,1e-3),0.80); sx=min(max(sx,1e-4),1e2); nv=min(max(nv,1e-10),1e2);
        end
    end
end

function [x_out,v_out,x_post]=module_a(x_in,v_in,y,A,nv)
    [M,N]=size(A); c=v_in/(v_in+nv);
    x_post=x_in+c*(A'*(y-A*x_in));
    alpha=1-(M/N)*c; alpha=max(1e-10,min(1-1e-10,alpha));
    v_out=(alpha/(1-alpha))*v_in; x_out=(x_post-alpha*x_in)/(1-alpha);
end

function [x_out,v_out,x_post,post]=module_b(x_in,v_in,rho,sx)
    p0=(1-rho)./sqrt(2*pi*v_in).*exp(-x_in.^2/(2*v_in));
    p1=rho./sqrt(2*pi*(sx+v_in)).*exp(-x_in.^2/(2*(sx+v_in)));
    gamma=p1./(p0+p1);
    scale=sx/(sx+v_in); mu=scale*x_in; nu=sx*v_in/(sx+v_in);
    x_post=gamma.*mu; vvec=gamma.*(mu.^2+nu)-x_post.^2;
    alpha=scale*mean(gamma+sx.*x_in.^2.*p0.*p1/v_in/(sx+v_in)./(p0+p1).^2);
    alpha=max(1e-10,min(1-1e-10,alpha));
    v_out=(alpha/(1-alpha))*v_in; x_out=(x_post-alpha*x_in)/(1-alpha);
    post.gamma=gamma; post.mu=mu; post.nu=nu; post.vvec=vvec;
end

function s = oscillation_metric(mse)
    % mean |relative change| over the last third of iterations (log domain)
    L = numel(mse); tail = mse(round(2*L/3):end);
    s = mean(abs(diff(log(tail))));
end

function out = ternary(cond,a,b)
    if cond, out=a; else, out=b; end
end
