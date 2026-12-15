function [M_est, Sest, Up, my, theta] = deep_mvsa_invflow(Y, p, varargin)
%% DeepMVSA-InvFlow v1.1: Invertible Coupled Q + Nonlinear Attention
%  + Spatial Smoothness + FOURIER FEATURE coordinates
%  + CHANCE CONSTRAINT (noise-aware enclosure, inherited from RMVSA)
%  + MINI-BATCH training (v1.1) + hard-constraint QP POLISH (v1.1)
%  Q = L * Q0 * R, L: unit lower-tri, R: upper-tri with positive diagonal.
%  A_eff = A_base + c * G .* (A_base.^2)
%
% v1.1 (2026-09-25):
%   - MINIBATCH (default 0 = full batch, v1.0 behaviour). MINIBATCH > 0
%     turns on stochastic mini-batch training: at every iteration a random
%     subset of MINIBATCH pixels is drawn (sampling with replacement,
%     randi) and the per-pixel losses (reconstruction / nonneg / sumone /
%     enclosure / chance-constraint) are evaluated on that subset only.
%     Sum-type per-pixel losses are rescaled by N/B so that their
%     magnitude stays comparable to the full-batch loss; mean-type losses
%     (recon, cc) are batch means (unbiased estimators of the full means).
%     Because the number of optimisation variables (network weights +
%     L/R factors) does NOT depend on N, mini-batch decouples the
%     optimisation memory footprint from N.
%     NOTE: the spatial smoothness term needs a regular grid and is
%     therefore automatically DISABLED (with a warning) when MINIBATCH>0.
%   - BATCHFUN (default [] = off): optional function handle for STREAMING
%     mode, Ybatch = BATCHFUN(B) must return a fresh L x B block of raw
%     (band-space) pixels. In this mode the input Y acts as a PILOT sample
%     used only for preprocessing (affine-set estimation, spherization,
%     VCA initialisation, noise-covariance projection); every training
%     iteration transforms a freshly generated batch into the working
%     space, so the full data set never needs to be materialised.
%     Coordinates for streamed pixels are drawn uniformly in [-1,1]
%     (plus Fourier features), i.e. no spatial structure is assumed.
%     Requires MINIBATCH > 0.
%   - POLISH (default 0 = off, v1.0 behaviour): after training, run a
%     hard-constraint polish in the spherised/working space (subfunction
%     polish_qp, same logic as the standalone qp_polish.m and the
%     validated Python reference):
%       (a) feasibility expansion: repeat M <- M + 0.5*(M - mean(M,2))
%           (columns pushed away from the centroid) until the chance
%           constraint Q*Y >= -margin holds for all pixels, with
%           margin_i = ALPHA*sqrt(Q(i,:)*Cproj*Q(i,:)'), at most 200
%           expansions;
%       (b) POLISH_ITERS (default 3) RMVSA-style QP iterations:
%           min_Q 1/2||Q - Q_k||_F^2-type quadratic subproblem of
%           -log|det Q| (Hessian mu*I + diag(g.^2), g = -inv(Q_k)'),
%           subject to the linearised hard chance constraint
%           Q*Y >= -ALPHA*sqrt(diag(Q_k*Cproj*Q_k')) and the affine-set
%           equality, solved with the group's quadProg.m exactly as in
%           rmvsa_LiAlex (falls back to MATLAB's quadprog if quadProg is
%           not on the path).
%     POLISH requires CN (noise covariance); if LAMBDA_CC == 0 but
%     POLISH == 1, Cproj is still computed. When POLISH is active the
%     returned abundances Sest are recomputed from the polished Q
%     (clip + sum-to-one normalisation of Q*Y_work), since the network
%     abundances no longer correspond to the polished simplex.
%   - Backward compatibility: with MINIBATCH=0, BATCHFUN=[], POLISH=0 the
%     code path is identical to v1.0.
% v1.0 (2026-09-25):
%   - CHANCE CONSTRAINT (restores the key robustness mechanism of RMVSA,
%     Zhang & Li et al., IEEE TGRS 2017): in RMVSA the enclosure
%     inequalities are enforced as the hard chance constraint
%         q_i' * y_n >= -alpha * sqrt(q_i' * Cproj * q_i),  for all n,
%     where Cproj is the projected noise covariance. v0.9 dropped it
%     (no noise model at all). v1.0 re-introduces it as a differentiable
%     soft penalty, consistent with the penalty-based deep framework:
%         loss_cc = LAMBDA_CC * (1/N) * sum( min(Q*Y + margin, 0).^2 ),
%         margin_i = ALPHA * sqrt(Q(i,:) * Cproj * Q(i,:)'),
%     with analytic gradients chained through Q = L*Q0*R (verified by
%     finite differences). With ALPHA = 0 it reduces to LAMBDA_ENCLOSE;
%     the chance-constraint margin widens the feasible set exactly where
%     the noise level (per simplex face) requires it.
%     New parameters: ALPHA (default 0.05, as in the RMVSA paper),
%     CN (L x L noise covariance, e.g. from estNoise; default [] -> the
%     term is DISABLED and a warning is issued if LAMBDA_CC > 0),
%     LAMBDA_CC (default 5; 0 = off, v0.9 behaviour).
% v0.9 (2026-09-22):
%   - SPECTRAL SMOOTHNESS PRIOR (LAMBDA_SMOOTH, default 0.1; 0 = off):
%     2nd-difference Tikhonov penalty on the BAND-SPACE endmembers,
%     gradient chained through M = inv(Q) like LAMBDA_MNONNEG.
% v0.8 (2026-09-21):
%   - ENDMEMBER NON-NEGATIVITY: (1) soft penalty
%     LAMBDA_MNONNEG * sum(min(M_band,0).^2); (2) final projection
%     M_est = max(M_est,0) on the returned endmembers.
% v0.6 (2026-09-21):
%   - SPATIAL TERM NORMALIZATION FIX: 4-neighbour Laplacian penalty is
%     now divided by N, making LAMBDA_SPATIAL resolution-independent
%     (use ~20).
% v0.4 (2026-09-21):
%   - FOURIER FEATURE encoding of pixel coordinates (NeRF-style).
%
% Optional terms (default off unless stated):
%   LAMBDA_ENCLOSE : data-enclosure penalty sum(min(Q*Y,0).^2)
%                    (special case of the chance constraint with ALPHA=0).
%   LAMBDA_CC      : chance-constraint penalty (v1.0), requires CN.
%   LAMBDA_SPATIAL : spatial smoothness of the abundance maps
%                    (4-neighbour grid Laplacian, 1/N normalised).
%   IMG_H / IMG_W  : spatial dimensions of the scene (e.g. Cuprite 250 x 191).
%   MINIBATCH      : pixels per stochastic iteration (0 = full batch).
%   BATCHFUN       : streaming batch generator handle (v1.1, see above).
%   POLISH         : hard-constraint QP polish after training (v1.1).
%   POLISH_ITERS   : number of QP iterations in the polish (default 3).

pStruct = inputParser;
addParameter(pStruct, 'MM_ITERS', 2500, @isnumeric);
addParameter(pStruct, 'WARM_UP', 600, @isnumeric);
addParameter(pStruct, 'LR', 3e-4, @isnumeric);
addParameter(pStruct, 'LAMBDA_VOL', 0.005, @isnumeric);
addParameter(pStruct, 'LAMBDA_NONNEG', 3, @isnumeric);
addParameter(pStruct, 'LAMBDA_EQ', 80, @isnumeric);
addParameter(pStruct, 'LAMBDA_SUMONE', 2, @isnumeric);
addParameter(pStruct, 'LAMBDA_ENCLOSE', 0, @isnumeric);   % enclosure term (synthetic data)
addParameter(pStruct, 'LAMBDA_SPATIAL', 0, @isnumeric);   % spatial smoothness (image data)
addParameter(pStruct, 'LAMBDA_MNONNEG', 10, @isnumeric);  % endmember non-negativity (band space)
addParameter(pStruct, 'LAMBDA_SMOOTH', 0.1, @isnumeric);  % spectral smoothness (0 = off)
addParameter(pStruct, 'LAMBDA_CC', 5, @isnumeric);        % chance-constraint penalty (v1.0)
addParameter(pStruct, 'ALPHA', 0.05, @isnumeric);         % chance level, as in RMVSA (v1.0)
addParameter(pStruct, 'CN', [], @isnumeric);              % L x L noise covariance, e.g. estNoise
addParameter(pStruct, 'IMG_H', [], @isnumeric);           % scene height  (rows)
addParameter(pStruct, 'IMG_W', [], @isnumeric);           % scene width   (cols)
addParameter(pStruct, 'M0', [], @isnumeric);
addParameter(pStruct, 'spherize', 'yes', @ischar);
addParameter(pStruct, 'verbose', 1, @isnumeric);
addParameter(pStruct, 'FF_K', 6, @isnumeric);             % Fourier feature bands
% ---- v1.1 new parameters (defaults preserve v1.0 behaviour) ----
addParameter(pStruct, 'MINIBATCH', 0, @isnumeric);        % 0 = full batch
addParameter(pStruct, 'BATCHFUN', [], ...
    @(x) isempty(x) || isa(x, 'function_handle'));        % streaming generator
addParameter(pStruct, 'POLISH', 0, @isnumeric);           % hard QP polish
addParameter(pStruct, 'POLISH_ITERS', 3, @isnumeric);     % QP iterations
parse(pStruct, varargin{:});

[L, N] = size(Y);
MINIBATCH = round(pStruct.Results.MINIBATCH);
BATCHFUN  = pStruct.Results.BATCHFUN;
use_batchfun = ~isempty(BATCHFUN);
if use_batchfun && MINIBATCH <= 0
    error('BATCHFUN (streaming mode) requires MINIBATCH > 0.');
end

% v1.1: the spatial term requires a regular full grid -> off in mini-batch mode
LAMBDA_SPATIAL_EFF = pStruct.Results.LAMBDA_SPATIAL;
if MINIBATCH > 0 && LAMBDA_SPATIAL_EFF > 0
    warning(['MINIBATCH mode: the spatial smoothness term needs a regular ' ...
        'grid and is automatically disabled (LAMBDA_SPATIAL := 0).']);
    LAMBDA_SPATIAL_EFF = 0;
end

%% --------------------- Preprocessing ---------------------
my = mean(Y,2); Yc = Y - repmat(my,1,N);
[Up, D] = svds(Yc*Yc'/N, p-1);
Yp = Up*Up'*Yc + repmat(my,1,N);
my_ortho = my - Up*Up'*my;
Up = [Up, my_ortho/sqrt(sum(my_ortho.^2))];
Y_proj = Up'*Yp;

if strcmp(pStruct.Results.spherize, 'yes')
    lambda_reg = 1e-10;
    C = diag(1./sqrt(diag(D+lambda_reg*eye(p-1))));
    Ys = C*Up(:,1:p-1)'*(Yp-repmat(my,1,N));
    Ys(p,:) = 1; Ys = Ys/sqrt(p);
    Y_work = Ys;
else
    Y_work = Y_proj; lambda_reg = 0;
end

%% --------- v1.0/v1.1: project the noise covariance -----------------------
%  Same transformation chain as rmvsa_LiAlex: Cproj = Up'*Cn*Up, and after
%  spherization Cproj = S*Cproj*S' (see the RMVSA code, "comment by Li").
%  v1.1: Cproj is also needed by POLISH even when LAMBDA_CC == 0.
Cproj = [];
if pStruct.Results.LAMBDA_CC > 0 || pStruct.Results.POLISH > 0
    if isempty(pStruct.Results.CN)
        warning(['LAMBDA_CC > 0 or POLISH > 0 but CN (noise covariance) ' ...
                 'not supplied: chance constraint / polish disabled. ' ...
                 'Pass CN from estNoise.']);
    else
        Cproj = Up' * pStruct.Results.CN * Up;          % p x p, lifted coords
        if strcmp(pStruct.Results.spherize, 'yes')
            % Covariance pushforward through the actual spherization map:
            %   Y_work = S * (Up'*Yp) + const,  S = blkdiag(C, 1)/sqrt(p).
            % NOTE: DeepRMVSA's C is (p-1)x(p-1) (diagonal scaling only),
            % unlike RMVSA's pxp C (which included the F' rotation), so the
            % RMVSA line C'*Cproj*C does not apply here dimensionally.
            S = diag([1./sqrt(diag(D+lambda_reg*eye(p-1))); 1]) / sqrt(p);
            Cproj = S * Cproj * S';                     % spherised space, p x p
        end
        Cproj = (Cproj + Cproj')/2;                     % enforce symmetry
    end
end

%% --------- v0.8: lift operator for band-space endmember non-negativity ----
lift_ctx = [];
if pStruct.Results.LAMBDA_MNONNEG > 0 || pStruct.Results.LAMBDA_SMOOTH > 0
    if strcmp(pStruct.Results.spherize, 'yes')
        lift_ctx.mode   = 'sph';
        lift_ctx.Up_sub = Up(:,1:p-1);
        lift_ctx.sD     = sqrt(diag(D+lambda_reg*eye(p-1)));
        lift_ctx.my     = my;
        lift_ctx.sqp    = sqrt(p);
    else
        lift_ctx.mode    = 'proj';
        lift_ctx.Up_full = Up;
    end
end

clear Yc Yp Y_proj Ys Y; % EMIT: release band-space temporaries after preprocessing.
%% --------------------- Initialization ---------------------
if isempty(pStruct.Results.M0)
    M0 = VCA(Y_work, 'Endmembers', p, 'verbose', 'off');
else
    M0 = pStruct.Results.M0;
    if strcmp(pStruct.Results.spherize, 'yes')
        M0 = M0 - repmat(my,1,p);
        M0 = C*Up(:,1:p-1)'*M0;
        M0(p,:) = 1; M0 = M0/sqrt(p);
    else
        M0 = Up'*M0;
    end
end
Q0 = inv(M0);
qm = ones(1,N)*Y_work'*inv(Y_work*Y_work');

%% --------------------- Spatial coordinates ---------------------
% Priority: user-supplied IMG_H x IMG_W  >  auto-detected perfect rectangle
% >  1-D index fallback (no spatial structure assumed).
% v1.1: in streaming mode (BATCHFUN) the coordinates of the pilot pixels
% are still built as below, but each training batch draws fresh uniform
% coordinates (no spatial structure is attached to the stream).
H_img = pStruct.Results.IMG_H;
W_img = pStruct.Results.IMG_W;
if isempty(H_img) || isempty(W_img)
    H_img = round(sqrt(N)); W_img = round(N/H_img);
end
use_spatial = (H_img * W_img == N);
if use_spatial
    [gx, gy] = meshgrid(linspace(-1,1,W_img), linspace(-1,1,H_img));
    coords = [gx(:)'; gy(:)'];          % 2 x N, column-major = data ordering
else
    if LAMBDA_SPATIAL_EFF > 0
        warning('IMG_H x IMG_W (%d x %d) ~= N (%d): spatial term disabled.', ...
            H_img, W_img, N);
    end
    H_img = 1; W_img = N;
    coords = linspace(-1,1,N); coords = coords(:)';
end

%% --------------------- Fourier feature encoding ---------------------
if pStruct.Results.FF_K > 0
    K = pStruct.Results.FF_K;
    coords = fourier_encode(coords, K);             % v1.1: shared subfunction
    if pStruct.Results.verbose
        fprintf('Fourier features: K=%d, coordinate dim = %d\n', K, size(coords,1));
    end
else
    K = 0;
end
coord_dim = size(coords,1);

%% --------------------- A-Net parameters ---------------------
hidden = 32;
theta.W1 = 0.05*randn(hidden, coord_dim); theta.b1 = zeros(hidden,1);
theta.W2 = 0.05*randn(hidden, hidden);    theta.b2 = zeros(hidden,1);
theta.W3 = 0.05*randn(p, hidden);         theta.b3 = zeros(p,1);
theta.Wg1 = 0.05*randn(hidden, coord_dim); theta.bg1 = zeros(hidden,1);
theta.Wg2 = 0.05*randn(p, hidden);         theta.bg2 = zeros(p,1);
theta.c = 0.05;

%% --------------------- Invertible Q: Q = L * Q0 * R ---------------------
theta.L = zeros(p,p);       % strict lower triangular
theta.R = zeros(p,p);       % strict upper triangular
theta.r_log = zeros(p,1);   % R diagonal log

%% --------------------- Adam states ---------------------
m = init_adam(theta);
v = init_adam(theta);
lr = pStruct.Results.LR;
iter = 0;

%% --------- v1.1: context for raw-batch -> working-space transform --------
%  Used only in streaming mode (BATCHFUN). Applies exactly the same
%  preprocessing chain as above to a freshly generated raw batch.
tfm = [];
if use_batchfun
    tfm.spherize = pStruct.Results.spherize;
    tfm.my    = my;
    tfm.Up    = Up;
    tfm.p     = p;
    if strcmp(pStruct.Results.spherize, 'yes')
        tfm.C      = C;                     % (p-1) x (p-1) diagonal scaling
        tfm.Upsub  = Up(:,1:p-1);
    end
    if pStruct.Results.verbose
        fprintf(['v1.1 streaming mode: pilot N=%d used for preprocessing, ' ...
            'training batches of B=%d generated on the fly.\n'], N, MINIBATCH);
    end
end

%% --------------------- Warm-up (linear, Q fixed at Q0) ---------------------
if pStruct.Results.verbose, fprintf('Warm-up (linear, fixed Q)...\n'); end
for k = 1:pStruct.Results.WARM_UP
    % v1.1: full batch (v1.0 behaviour) or random mini-batch / streamed batch
    [Yb, cb, pix_scale] = get_batch(Y_work, coords, MINIBATCH, BATCHFUN, K, tfm);
    [loss, grad] = compute_gradients_invflow(theta, Yb, cb, Q0, qm, p, ...
        0, pStruct.Results.LAMBDA_NONNEG, pStruct.Results.LAMBDA_EQ, ...
        pStruct.Results.LAMBDA_SUMONE, pStruct.Results.LAMBDA_ENCLOSE, ...
        LAMBDA_SPATIAL_EFF, H_img, W_img, true, ...
        pStruct.Results.LAMBDA_MNONNEG, pStruct.Results.LAMBDA_SMOOTH, lift_ctx, ...
        pStruct.Results.LAMBDA_CC, pStruct.Results.ALPHA, Cproj, pix_scale);
    % Warm-up promises Q=Q0: do not update its invertible factors.
    grad.L(:)=0; grad.R(:)=0; grad.r_log(:)=0;
    [theta, m, v] = adam_update_struct(theta, grad, m, v, iter+1, lr);
    iter = iter + 1;
    if pStruct.Results.verbose && mod(k,100)==0
        fprintf('Warm-up %d/%d, loss=%.6f\n', k, pStruct.Results.WARM_UP, loss);
    end
end
assert(~any(theta.L(:)) && ~any(theta.R(:)) && ~any(theta.r_log(:)), ...
    'deep_mvsa_invflow:WarmupQChanged','Warm-up changed the fixed simplex.');

%% --------------------- Joint training ---------------------
if pStruct.Results.verbose, fprintf('Joint training (invertible Q + nonlinear)...\n'); end
n_joint = pStruct.Results.MM_ITERS - pStruct.Results.WARM_UP;
for k = 1:n_joint
    [Yb, cb, pix_scale] = get_batch(Y_work, coords, MINIBATCH, BATCHFUN, K, tfm);
    [loss, grad] = compute_gradients_invflow(theta, Yb, cb, Q0, qm, p, ...
        pStruct.Results.LAMBDA_VOL, pStruct.Results.LAMBDA_NONNEG, ...
        pStruct.Results.LAMBDA_EQ, pStruct.Results.LAMBDA_SUMONE, ...
        pStruct.Results.LAMBDA_ENCLOSE, ...
        LAMBDA_SPATIAL_EFF, H_img, W_img, false, ...
        pStruct.Results.LAMBDA_MNONNEG, pStruct.Results.LAMBDA_SMOOTH, lift_ctx, ...
        pStruct.Results.LAMBDA_CC, pStruct.Results.ALPHA, Cproj, pix_scale);
    [theta, m, v] = adam_update_struct(theta, grad, m, v, iter+1, lr);
    iter = iter + 1;
    if pStruct.Results.verbose && mod(k,100)==0
        fprintf('Joint %d/%d, loss=%.6f, c=%.4f\n', k, n_joint, loss, theta.c);
    end
end

%% --------------------- v1.1: hard-constraint QP polish -------------------
L_mat = eye(p) + tril(theta.L, -1);
R_mat = diag(exp(theta.r_log)) + triu(theta.R, 1);
Q = L_mat * Q0 * R_mat;
polished = false;
if pStruct.Results.POLISH > 0
    if isempty(Cproj)
        warning('POLISH=1 requires CN (noise covariance); polish skipped.');
    elseif exist('quadProg','file') == 0 && exist('quadprog','file') == 0
        warning(['POLISH=1 but neither quadProg.m nor quadprog found on ' ...
            'the path; polish skipped.']);
    else
        if pStruct.Results.verbose
            fprintf('Hard-constraint polish (%d QP iterations)...\n', ...
                round(pStruct.Results.POLISH_ITERS));
        end
        Q = polish_qp(Y_work, Q, pStruct.Results.ALPHA, Cproj, ...
            round(pStruct.Results.POLISH_ITERS), pStruct.Results.verbose);
        polished = true;
    end
end

%% --------------------- Recover endmembers ---------------------
A_eff=zeros(p,size(coords,2));
for first=1:8192:size(coords,2)
 ix=first:min(first+8191,size(coords,2));A_eff(:,ix)=abundance_net_forward_nl(coords(:,ix),theta,false);
end % Same pointwise network, bounded-memory final forward.

M_sub = inv(Q);
if polished
    % v1.1: network abundances no longer correspond to the polished
    % simplex -> recompute abundances from the polished Q in the working
    % space (clip negatives, renormalise to sum one). For a full band-space
    % FCLS re-estimation use constrained_ls(M_est, Y) at the caller side.
    Sest = Q * Y_work;
    Sest = max(Sest, 0);
    sA = sum(Sest, 1); sA(sA <= 0) = 1;
    Sest = Sest ./ repmat(sA, p, 1);
else
    Sest = A_eff;                            % v1.0 behaviour
end
if strcmp(pStruct.Results.spherize, 'yes')
    M_sub = M_sub*sqrt(p);
    M_sub = M_sub(1:p-1,:);
    M_est = Up(:,1:p-1)*diag(sqrt(diag(D+lambda_reg*eye(p-1))))*M_sub + repmat(my,1,p);
else
    M_est = Up*M_sub;
end
M_est = max(M_est, 0);   % v0.8: endmember spectra are physically non-negative
end

%% ===================== Sub-functions =====================
function adam = init_adam(theta)
fields = fieldnames(theta);
adam = struct();
for i = 1:numel(fields)
    f = fields{i};
    adam.(f) = zeros(size(theta.(f)));
end
end

function enc = fourier_encode(coords, K)
% v1.1: NeRF-style Fourier feature encoding, extracted as a subfunction so
% that full-batch pixels and streamed mini-batches share the same code.
%   coords : d x N raw coordinates (in [-1,1])
%   enc    : d*(1+2K) x N  [t, sin(2^k*pi*t), cos(2^k*pi*t)] per dimension
% Produces bit-identical output to the inline v1.0 loop.
freqs = (2.^(0:K-1)) * pi;                      % 1 x K
enc = zeros(size(coords,1)*(1+2*K), size(coords,2));
r = 1;
for d = 1:size(coords,1)
    t = coords(d,:);                            % 1 x N
    enc(r,:) = t;                                  r = r+1;
    enc(r:r+K-1,:) = sin(t'*freqs).';              r = r+K;
    enc(r:r+K-1,:) = cos(t'*freqs).';              r = r+K;
end
end

function Yw = raw_to_work(Yraw, tfm)
% v1.1 streaming helper: transform a raw band-space batch (L x B) into the
% working (spherised / projected) coordinates, replicating the
% preprocessing chain applied to the pilot data.
B = size(Yraw, 2);
if strcmp(tfm.spherize, 'yes')
    Yw = tfm.C * tfm.Upsub' * (Yraw - repmat(tfm.my, 1, B));
    Yw(tfm.p, :) = 1;
    Yw = Yw / sqrt(tfm.p);
else
    % Yp = U1*U1'*(Y-my) + my ;  Yw = Up'*Yp   (same as the pilot path)
    U1 = tfm.Up(:, 1:tfm.p-1);
    Yp = U1 * (U1' * (Yraw - repmat(tfm.my, 1, B))) + repmat(tfm.my, 1, B);
    Yw = tfm.Up' * Yp;
end
end

function [Yb, cb, pix_scale] = get_batch(Y_work, coords, MINIBATCH, BATCHFUN, K, tfm)
% v1.1: select the pixels (and their coordinates) for one iteration.
%   MINIBATCH = 0          -> full batch, pix_scale = 1 (exact v1.0 path)
%   MINIBATCH > 0, no BATCHFUN -> random subset with replacement (randi);
%                                 sum-type per-pixel losses are rescaled by
%                                 pix_scale = N/B to keep their magnitude
%                                 comparable to the full-batch loss.
%   BATCHFUN non-empty     -> fresh streamed batch (raw -> working space);
%                                 coordinates uniform in [-1,1] (+ Fourier);
%                                 stream length unknown -> pix_scale = 1.
if MINIBATCH <= 0
    Yb = Y_work; cb = coords; pix_scale = 1;
    return;
end
B = MINIBATCH;
if ~isempty(BATCHFUN)
    Yb = raw_to_work(BATCHFUN(B), tfm);
    cb = 2*rand(1, B) - 1;                      % 1 x B uniform coords
    if K > 0
        cb = fourier_encode(cb, K);
    end
    pix_scale = 1;
else
    Nb = size(Y_work, 2);
    idx = randi(Nb, 1, B);                      % sampling with replacement
    Yb = Y_work(:, idx);
    cb = coords(:, idx);
    pix_scale = Nb / B;
end
end

function [A_eff, A_base, G, cache] = abundance_net_forward_nl(coords, theta, warm_up)
Z1 = theta.W1*coords + theta.b1; H1 = tanh(Z1);
Z2 = theta.W2*H1 + theta.b2;     H2 = tanh(Z2);
Z3 = theta.W3*H2 + theta.b3;
Z3 = Z3 - max(Z3,[],1); expZ = exp(Z3);
A_base = expZ ./ sum(expZ,1);

if warm_up
    Zg1=[];Hg1=[];Zg2=[];G=[];
else
    Zg1 = theta.Wg1*coords + theta.bg1; Hg1 = tanh(Zg1);
    Zg2 = theta.Wg2*Hg1 + theta.bg2;
    G = 1./(1+exp(-Zg2));
end

c = warm_up*0 + (1-warm_up)*theta.c;
if warm_up,A_eff=A_base;else,A_eff = A_base + c*(G.*(A_base.^2));end

cache.Z1=Z1; cache.H1=H1; cache.Z2=Z2; cache.H2=H2; cache.Z3=Z3;
cache.expZ=expZ; cache.coords=coords;
cache.Zg1=Zg1; cache.Hg1=Hg1; cache.Zg2=Zg2; cache.G=G;
cache.A_base=A_base; cache.c=c; cache.warm_up=warm_up;
end

function grad = abundance_net_backward_nl(dA_eff, cache, theta)
A_base = cache.A_base; G = cache.G; c = cache.c; warm_up = cache.warm_up;

if warm_up
    dA_base=dA_eff;dG=[];dc=0;
else
    dA_base = dA_eff + 2*c*G.*A_base.*dA_eff;
    dG = c*(A_base.^2).*dA_eff;
    dc = sum(sum((G.*(A_base.^2)).*dA_eff));
end

if warm_up
    grad.Wg1 = zeros(size(theta.Wg1)); grad.bg1 = zeros(size(theta.bg1));
    grad.Wg2 = zeros(size(theta.Wg2)); grad.bg2 = zeros(size(theta.bg2));
    grad.c = 0;
else
    dZg2 = dG.*(G.*(1-G));
    grad.Wg2 = dZg2*cache.Hg1'; grad.bg2 = sum(dZg2,2);
    dHg1 = theta.Wg2'*dZg2;
    dZg1 = dHg1.*(1-cache.Hg1.^2);
    grad.Wg1 = dZg1*cache.coords'; grad.bg1 = sum(dZg1,2);
    grad.c = dc;
end

A = cache.expZ ./ sum(cache.expZ,1);
dZ3 = A.*(dA_base - sum(A.*dA_base,1));
grad.W3 = dZ3*cache.H2'; grad.b3 = sum(dZ3,2);
dH2 = theta.W3'*dZ3;
dZ2 = dH2.*(1-cache.H2.^2);
grad.W2 = dZ2*cache.H1'; grad.b2 = sum(dZ2,2);
dH1 = theta.W2'*dZ2;
dZ1 = dH1.*(1-cache.H1.^2);
grad.W1 = dZ1*cache.coords'; grad.b1 = sum(dZ1,2);
end

function [loss, grad] = compute_gradients_invflow(theta, Y, coords, Q0, qm, p, ...
    lambda_vol, lambda_nonneg, lambda_eq, lambda_sumone, lambda_enclose, ...
    lambda_spatial, H_img, W_img, warm_up, lambda_mnn, lambda_smooth, lift_ctx, ...
    lambda_cc, alpha, Cproj, pix_scale)                            % <<< v1.1 args
% pix_scale (v1.1): N/B rescaling of the sum-type per-pixel losses
% (nonneg / sumone / enclose) under mini-batch sampling; pix_scale = 1
% reproduces the exact v1.0 full-batch computation.
L_mat = eye(p) + tril(theta.L, -1);
R_mat = diag(exp(theta.r_log)) + triu(theta.R, 1);
Q = L_mat * Q0 * R_mat;
M = inv(Q); % p is small, numerically safe

[A_eff, A_base, G, cache] = abundance_net_forward_nl(coords, theta, warm_up);

Y_hat = M * A_eff;
diff = Y_hat - Y;
loss_recon = mean(sum(diff.^2,1));          % mean over pixels: batch mean is unbiased

loss_vol = -sum(theta.r_log); % log|det(Q0)| omitted as constant

penalty = min(A_eff,0);
loss_nonneg = pix_scale * sum(penalty(:).^2);                   % <<< v1.1 scale（v3.2: 去 'all'，兼容 R2016b）

sum_A = sum(A_eff,1);
loss_sumone = pix_scale * sum((sum_A(:)-1).^2);                 % <<< v1.1 scale（v3.2: 去 'all'）

col_sums = sum(Q,1);
loss_eq = sum((col_sums(:) - qm(:)).^2);   % v3.2: 去 'all'（列和语义不变）

% --- optional data-enclosure penalty QY >= 0 ---
QY = Q*Y;
pen_enclose = min(QY, 0);
loss_enclose = pix_scale * sum(pen_enclose(:).^2);              % <<< v1.1 scale（v3.2: 去 'all'）

% --- v1.0: chance constraint (soft, noise-aware enclosure) -------------
%  Feasible set of RMVSA: q_i' y_n >= -alpha*sqrt(q_i' Cproj q_i).
%  Soft version: penalty on min(QY + margin, 0), margin_i =
%  alpha*sqrt(Q(i,:)*Cproj*Q(i,:)'). Mean over pixels (resolution-free).
loss_cc = 0;
grad_Q_cc = zeros(p,p);
N = size(Y,2);
if lambda_cc > 0 && ~isempty(Cproj)
    sm  = sqrt(max(diag(Q*Cproj*Q'), 1e-30));       % p x 1, sqrt(q_i' C q_i)
    margin = alpha * sm;                             % p x 1
    V = min(QY + repmat(margin,1,N), 0);             % p x N violations
    loss_cc = sum(V(:).^2) / N;                      % mean over pixels（v3.2: 去 'all'）
    % d loss_cc / d Q = (2/N) [ V*Y' + alpha*(sum(V,2)./sm) .* (Q*Cproj) ]
    grad_Q_cc = (2/N) * ( V*Y' + ...
        alpha * repmat(sum(V,2)./sm, 1, p) .* (Q*Cproj) );
end

% --- optional spatial smoothness of the abundance maps (4-neighbour
%     grid Laplacian):  sum_{adjacent (i,j)} ||a_i - a_j||^2  ---
%  v1.1: never active in mini-batch mode (LAMBDA_SPATIAL forced to 0
%  upstream), and the grid test below additionally requires the batch to
%  cover the full scene.
loss_spatial = 0;
if lambda_spatial > 0 && H_img*W_img == size(Y,2)
    A3  = reshape(A_eff, p, H_img, W_img);
    Dh  = A3(:,2:end,:) - A3(:,1:end-1,:);   % vertical neighbour diffs
    Dw  = A3(:,:,2:end) - A3(:,:,1:end-1);   % horizontal neighbour diffs
    loss_spatial = (sum(Dh(:).^2) + sum(Dw(:).^2)) / size(Y,2);  % v0.6: mean over pixels（v3.2: 去 'all'）
end

loss = loss_recon + lambda_vol*loss_vol + lambda_nonneg*loss_nonneg + ...
    lambda_sumone*loss_sumone + lambda_eq*loss_eq + ...
    lambda_enclose*loss_enclose + lambda_spatial*loss_spatial + ...
    lambda_cc*loss_cc;                                              % <<< v1.0

dY_hat = 2*diff/N;
dM = dY_hat * A_eff';

% --- v0.8/v0.9: band-space endmember priors (spectra >= 0; spectral smoothness)
if (lambda_mnn > 0 || lambda_smooth > 0) && ~isempty(lift_ctx)
    if strcmp(lift_ctx.mode, 'sph')
        M_band = lift_ctx.Up_sub * (lift_ctx.sD .* (lift_ctx.sqp*M(1:p-1,:))) ...
               + lift_ctx.my;                                   % L x p
    else
        M_band = lift_ctx.Up_full * M;
    end
    dM_band = zeros(size(M_band));
    if lambda_mnn > 0
        pen_M = min(M_band, 0);
        loss  = loss + lambda_mnn * sum(pen_M(:).^2);   % v3.2: 去 'all'
        dM_band = dM_band + 2*lambda_mnn*pen_M;                 % L x p
    end
    if lambda_smooth > 0
        % 2nd-difference Tikhonov on the band-space endmembers.
        D2M = M_band(3:end,:) - 2*M_band(2:end-1,:) + M_band(1:end-2,:);
        loss = loss + lambda_smooth * sum(D2M(:).^2);   % v3.2: 去 'all'
        g2 = zeros(size(M_band));
        g2(3:end,:)   = g2(3:end,:)   + 2*lambda_smooth*D2M;
        g2(2:end-1,:) = g2(2:end-1,:) - 4*lambda_smooth*D2M;
        g2(1:end-2,:) = g2(1:end-2,:) + 2*lambda_smooth*D2M;
        dM_band = dM_band + g2;
    end
    if strcmp(lift_ctx.mode, 'sph')
        gmnn = zeros(p,p);
        gmnn(1:p-1,:) = lift_ctx.sqp * (lift_ctx.sD .* (lift_ctx.Up_sub' * dM_band));
    else
        gmnn = lift_ctx.Up_full' * dM_band;
    end
    dM = dM + gmnn;   % chain rule through M = inv(Q) handled below
end

grad_Q_recon = -M' * dM * M';
grad_Q_eq = 2 * repmat(col_sums - qm, p, 1);
grad_Q_enclose = pix_scale * 2 * pen_enclose * Y';                % <<< v1.1 scale
grad_Q_clean = grad_Q_recon + lambda_eq * grad_Q_eq + lambda_enclose * grad_Q_enclose ...
    + lambda_cc * grad_Q_cc;                                        % <<< v1.0

% Map Q-gradients to triangular parameters
grad_L_mat = grad_Q_clean * R_mat' * Q0';
grad_R_mat = Q0' * L_mat' * grad_Q_clean;
grad.L = tril(grad_L_mat, -1);
grad.R = triu(grad_R_mat, 1);
grad.r_log = diag(grad_R_mat) .* exp(theta.r_log) - lambda_vol;

% Backprop to abundance network
dA_eff = M' * dY_hat + 2*lambda_nonneg*pix_scale*penalty + ...    % <<< v1.1 scale
    2*lambda_sumone*pix_scale*repmat(sum_A-1, p, 1);              % <<< v1.1 scale

% gradient of the spatial penalty: 2 * (grid Laplacian) * A
if lambda_spatial > 0 && H_img*W_img == N
    G3 = zeros(p, H_img, W_img);
    G3(:,1:end-1,:) = G3(:,1:end-1,:) - Dh;
    G3(:,2:end,:)   = G3(:,2:end,:)   + Dh;
    G3(:,:,1:end-1) = G3(:,:,1:end-1) - Dw;
    G3(:,:,2:end)   = G3(:,:,2:end)   + Dw;
    dA_eff = dA_eff + 2*lambda_spatial*reshape(G3, p, N)/N;   % v0.6: mean over pixels
end

grad_net = abundance_net_backward_nl(dA_eff, cache, theta);
grad.W1 = grad_net.W1; grad.b1 = grad_net.b1;
grad.W2 = grad_net.W2; grad.b2 = grad_net.b2;
grad.W3 = grad_net.W3; grad.b3 = grad_net.b3;
grad.Wg1 = grad_net.Wg1; grad.bg1 = grad_net.bg1;
grad.Wg2 = grad_net.Wg2; grad.bg2 = grad_net.bg2;
grad.c = grad_net.c;
end

function [theta, m, v] = adam_update_struct(theta, grad, m, v, iter, lr)
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
fields = fieldnames(theta);
for i = 1:numel(fields)
    f = fields{i};
    m.(f) = beta1*m.(f) + (1-beta1)*grad.(f);
    v.(f) = beta2*v.(f) + (1-beta2)*grad.(f).^2;
    m_hat = m.(f) / (1 - beta1^iter);
    v_hat = v.(f) / (1 - beta2^iter);
    theta.(f) = theta.(f) - lr * m_hat ./ (sqrt(v_hat) + eps);
end
end

function Q = polish_qp(Yw, Q, alpha, Cproj, iters, verbose)
%% v1.1: hard-constraint polish in the working (spherised) space.
%  Identical logic to the standalone qp_polish.m and to the validated
%  Python reference (demo_E1_synthetic.py / qp_polish).
%
%  Step (a) feasibility expansion: the QP is only meaningful from a
%  feasible point, so the simplex is expanded away from its centroid,
%      M <- M + 0.5*(M - mean(M,2)),   Q = inv(M),
%  until  Q*Yw >= -margin  holds for every pixel, where
%      margin_i = alpha*sqrt(Q(i,:)*Cproj*Q(i,:)'),
%  at most 200 expansions (same as the Python reference).
%
%  Step (b) RMVSA-style sequence of QPs (cf. rmvsa_LiAlex):
%      min_q  1/2 q'Hq + f'q
%      s.t.   Q*Yw >= repmat(b,N,1)   (hard chance constraint, b computed
%                                     from the CURRENT Q, i.e. linearised)
%             kron(eye(p),ones(1,p))*q = qm   (affine-set equalities)
%  with g = -inv(Q)' (gradient of -log|det Q|), H = mu*I + diag(g.^2),
%  f = g - H*q0. Solved with the group's quadProg.m using the exact
%  rmvsa_LiAlex calling convention quadProg(H, f, Yw, bI, E, qm, q0);
%  falls back to MATLAB's quadprog (sparse kron constraint matrix) if
%  quadProg is unavailable. Each QP step is followed by the RMVSA
%  bisection line search on -log|det Q| (at most 20 halvings) and the
%  usual relative termination test (tol_f = 1e-2).
p = size(Yw,1); N = size(Yw,2);
mu = 1e-6; tol_f = 1e-2;

% ---- (a) feasibility expansion ----
n_expand = 0;
for k = 1:200
    margin = alpha * sqrt(max(diag(Q*Cproj*Q'), 1e-30));    % p x 1
    viol = Q*Yw + repmat(margin, 1, N);
    if min(viol(:)) >= 0
        break;
    end
    M = inv(Q);
    M = M + 0.5*(M - repmat(mean(M,2), 1, p));
    Q = inv(M);
    n_expand = n_expand + 1;
end
if n_expand >= 200
    warning('polish_qp: could not make Q feasible after 200 expansions.');
elseif verbose && n_expand > 0
    fprintf('  [polish] feasibility expansions: %d\n', n_expand);
end

% ---- constraint matrices (rmvsa_LiAlex conventions) ----
E  = kron(eye(p), ones(1,p));                    % p x p^2 equalities
qm = (Yw*Yw') \ (Yw*ones(N,1));                  % p x 1
[~, qp_file_name] = fileparts(which('quadProg'));
use_group_qp = strcmp(qp_file_name, 'quadProg'); % Windows may resolve this name to quadprog.m.
f_back = inf;
fn = inf;

for it = 1:iters
    Minv = inv(Q);
    g = -Minv'; g = g(:);                        % gradient of -log|det Q|
    H = mu*eye(p*p) + diag(g.^2);                % quadratic approximation
    q0 = Q(:);
    f = g - H*q0;
    b = -alpha * sqrt(max(diag(Q*Cproj*Q'), 1e-30));   % chance margin (p x 1)
    f0 = -log(abs(det(Q)) + 1e-30);

    if use_group_qp
        bI = repmat(b, N, 1);                    % Np x 1, rmvsa_LiAlex ordering
        q = quadProg(H, f, Yw, bI, E, qm, q0);
    else
        % Fallback: MATLAB Optimization Toolbox quadprog.
        % vec(Q*Yw) = kron(Yw',eye(p))*Q(:)  >=  repmat(b,N,1)
        Ain = -kron(Yw', speye(p));              % Sparse (Np) x p^2; required for large-N quadprog.
        opts = optimoptions('quadprog', 'Display', 'off');
        % A sparse H forces quadprog's sparse solver even though p^2 is small.
        q = quadprog(sparse(H), f, Ain, -repmat(b, N, 1), E, qm, [], [], q0, opts);
    end
    Qn = reshape(q, p, p);
    fn = -log(abs(det(Qn)) + 1e-30);

    % line search: bisect towards the previous (feasible) Q
    Q0l = Q; cnt = 0;
    while f0 < fn && cnt < 20
        Qn = (Qn + Q0l)/2;
        fn = -log(abs(det(Qn)) + 1e-30);
        cnt = cnt + 1;
    end
    Q = Qn;
    if verbose
        fprintf('  [polish] QP %d/%d, f0 = %.4f, f = %.4f\n', it, iters, f0, fn);
    end
    if abs((f_back - fn)/(abs(fn) + 1e-30)) < tol_f
        break;
    end
    f_back = fn;
end
end
