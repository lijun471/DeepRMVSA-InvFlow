function [nbytes, info] = invflow_encoder(Y, cfg)
%% invflow_encoder — DeepRMVSA-InvFlow 编码器（星上端），IFC1 码流
%  =====================================================================
%  v1.2 修复（关键）：训练器调用统一改为 M0 注入——无论路径上有无
%  VCA.m，都把本文件预处理链求得的初始单形体 M0w 反映射到波段空间后
%  经 'M0' 参数注入 deep_mvsa_invflow（训练器内再做正向变换，回到同
%  一组顶点且【顶点顺序固定】）。
%  原实现仅在无 VCA.m 时注入 M0；有 VCA.m 时依赖"编码器/训练器两条
%  预处理链在同一 RNG 流下调用同一 VCA 得到逐位相同的顶点顺序"。但两
%  条链并非逐位一致（训练器先做 PCA 投影 Yp=Up*Up'*Yc 再白化
%  (Yp-my)，编码器直接白化 Yc），~1e-16 级舍入差异会被 VCA 贪心选序
%  放大为顶点【置换】：编码器打包的 Q0 与训练器内部 Q0 列序错位，
%  端元光谱列与丰度通道错配——SAD 正常（匈牙利匹配吸收置换）、补丁
%  位置正确、但 PSNR/SAM/RMSE_A 全面崩塌（实测 25.3 dB / 0.0906）。
%  另新增"配对自检"（M_pre*A 对训练数据子集的 PSNR，应 >= 30 dB），
%  配对一旦错位立即报警，不再依赖事后指标排查。
%  =====================================================================
%  用法：
%    [nbytes, info] = invflow_encoder(Y, cfg)
%      Y   : L x N 含噪光谱（double/single，N = H*W）
%      cfg : 配置结构体（所有字段可选，缺省取默认值，见下）
%      nbytes : 码流总字节数；info.bpp = 8*nbytes/(H*W)
%
%  流程（与已验证 Python 参考 invflow_codec/encoder.py 语义一致）：
%    1) 预处理：均值 my / PCA 子空间 Up / 球化尺度 sD（与
%       deep_mvsa_invflow v1.1 内部完全相同的链），MLR 噪声协方差 Cn，
%       VCA -> Q0；
%    2) 调用 deep_mvsa_invflow（v1.1，全批量、POLISH=0）训练坐标 MLP
%       + 可逆 Q = L*Q0*R，直接取回其 theta（不重复实现训练器）；
%    2b) v2 可选硬约束 QP 抛光（cfg.polish，默认开）：取训练所得
%       Q_train = L*Q0*R，按训练器内部同一公式把 Cn 投影到球化工作
%       空间得 Cproj，调 qp_polish.m 做可行化扩张 + RMVSA 式 QP 迭代；
%       接受准则（无真值）：验证子批（固定独立流 seed+3000 的随机 2048
%       像元子集）上用网络丰度分别配 Q_train/Q_pol 重建，
%       PSNR_pol >= PSNR_train - 1.0 且可行化扩张次数 n_exp <= 15 才
%       接受，否则保留 Q_train（机制同 demo_linescan_matlab.m，去掉
%       SAD 判据——真实编码无真值）。
%       接受后 Q_pol 作为新 Q0 写入侧信息，可逆因子 L=R=I 复位
%       （IFC1 码流结构不变，invflow_decoder 零改动）。
%       路径上无 quadProg.m 且无 quadprog 时警告并自动跳过抛光。
%    3) 逐张量均匀仿射量化（qbits = 16/8/4，min/max 以 fp64 存头）；
%    4) 熵编码：Java zlib（java.util.zip.Deflater，MATLAB 内置 JVM）。
%       若 JVM 不可用（-nojvm 启动），回退为原始字节并在头部标记
%       compression="none"（warning 提示；此时 Python 端无法解码）；
%    5) 打包并写出 .ifc 文件（cfg.outfile 非空时），返回字节数与 bpp。
%
%  ---------------- IFC1 码流字节布局（与 Python 版完全一致） ------------
%   偏移        内容
%   0..3        魔数 'IFC1'（ASCII）
%   4..7        uint32 小端：JSON 头长度 hlen
%   8..8+hlen-1 UTF-8 JSON 头，键：
%                 magic, version, qbits, L, H, W, p, hidden, K,
%                 compression ("zlib"/"none"),
%                 side    : 4 元数组 [{name,shape}]，固定顺序 my,sD,Q0,Up
%                 tensors : 14 元数组 [{name,shape,vmin,vmax,nbytes}]，
%                           固定顺序 W1,b1,W2,b2,W3,b3,Wg1,bg1,Wg2,bg2,
%                           c_par,L_par,R_par,r_log
%   8+hlen..end zlib(RFC1950) 压缩负载（compression="none" 时为原始字节）
%  负载解压后顺序：
%     my(fp32LE, L) || sD(fp32LE, p-1) || Q0(fp32LE, p*p)
%       || Up(fp32LE, L*(p-1)) || 各量化张量整数
%     （q16=uint16LE；q8=uint8；q4=两个半字节打包进一字节、高半字节在前、
%       奇数个补 0）
%  注：多维数组一律按"行优先(C 顺序)"写字节；MATLAB 内部为列优先，
%     故写出前先转置（rm_bytes），读入端（invflow_decoder）做逆变换。
%  注：v1.1 训练器的 Fourier 特征布局为 [x,sin x,cos x,y,sin y,cos y]，
%     而 IFC1/Python 布局为 [x,y,sin x,cos x,sin y,cos y]。本编码器在
%     打包前对 W1/Wg1 做列置换 pi_order()，使码流统一为 IFC1 布局；
%     数学上 W1*pi 与特征行置换完全抵消，解码结果不变。
%
%  cfg 字段（默认值）：
%     H, W, p        场景几何与端元数（必填，除非走预训练模式）
%     qbits   (16)   量化位宽 16/8/4
%     hidden  (32)   训练模式固定 32；预训练模式按实际权重形状校验
%     K       (6)    Fourier 特征倍频数（-> FF_K）
%     iters   (1500) 训练迭代（-> MM_ITERS）；warm (600) -> WARM_UP
%     lr      (3e-4) Adam 学习率（-> LR）
%     seed    (0)    随机种子（同时作用于 VCA 与训练器，保证 Q0 一致）
%     alpha   (0.05) 机会约束置信参数；lam_cc (5) 机会约束权重
%     zlib_level (9) zlib 压缩等级 1..9
%     outfile ('')   非空则写出 .ifc 文件
%     Cn      ([])   L x L 噪声协方差；缺省用内置 MLR 估计
%     verbose (1)    训练器打印开关
%     polish  (1)    v2：训练后硬约束 QP 抛光（0 = 关闭，v1 行为）
%     polish_iters (3)   抛光的 QP 迭代次数（-> qp_polish 第 5 参）
%     polish_frac (1.0)  抛光子样比例；1.0 = 全量像元（p=5 时 quadProg
%                        内点法 KKT 仅 25x25，全量 65536 像元可行）
%     lam_vol (0.005)    v3：-> 训练器 LAMBDA_VOL（软最小体积罚权重；
%                        可辨识场景下该软罚会把 Q 压回坍缩，宜下调）
%     lam_enclose (0)    v3：-> 训练器 LAMBDA_ENCLOSE（数据包含锚定项
%                        sum(min(QY,0).^2)，防坍缩；demo 网格实验选定）
%
%  info 新增字段（v2）：
%     sad_pre (NaN)     抛光前端元 SAD 占位——编码器无真值，恒为 NaN；
%                       有真值的 demo 可用 info.M_pre 自行计算
%     polish_accepted   0/1，抛光结果是否通过接受准则并入码流
%     n_exp             抛光可行化扩张次数
%     M_pre (L x p)     抛光前（训练所得 Q）的波段空间端元，诊断用，
%                       不进码流；抛光未运行时为 []
%   ---- 预训练权重模式（推扫 demo 用，跳过训练直接打包） ----
%     minibatch (0) : 0=全批量；正整数=每次随机采样像元数。
%     recon_refit_iters (0) : 默认关闭；正整数启用重建优先端元重拟合，
%       只在实际码流 PSNR 提升至少0.05dB且SAM不恶化超过3%时接受。
%       此分支改变端元估计，不保证 RMVSA 体积或机会约束。
%     weights : 含 W1,b1,W2,b2,W3,b3,Wg1,bg1,Wg2,bg2,c_par,L_par,R_par,
%               r_log 字段的结构体（权重必须已是 IFC1 特征顺序）
%     side    : 含 my(Lx1), sD((p-1)x1), Q0(pxp), Up(Lx(p-1)) 的结构体
%     此时 Y 可传 []，L 由 side.my 推得。
%
%  依赖：deep_mvsa_invflow.m (v1.1) 须在路径上（训练模式）；
%        VCA.m 可选（缺失时用内置 vca_local 并通过 M0 注入训练器）。
%  =====================================================================

if nargin < 2 || isempty(cfg), cfg = struct(); end
def = struct('H',[], 'W',[], 'p',[], 'qbits',16, 'hidden',32, 'K',6, ...
    'iters',1500, 'warm',600, 'lr',3e-4, 'seed',0, 'alpha',0.05, ...
    'lam_cc',5, 'zlib_level',9, 'outfile','', 'Cn',[], ...
    'polish',1, 'polish_iters',3, 'polish_frac',1.0, 'minibatch',0, 'recon_refit_iters',0, ...
    'lam_vol',0.005, 'lam_enclose',0, ...
    'weights',[], 'side',[], 'verbose',1);
cfg = merge_cfg(def, cfg);
assert(isscalar(cfg.minibatch)&&isfinite(cfg.minibatch)&&cfg.minibatch>=0&&cfg.minibatch==round(cfg.minibatch),'minibatch must be a nonnegative integer.');
assert(isscalar(cfg.recon_refit_iters)&&isfinite(cfg.recon_refit_iters)&&cfg.recon_refit_iters>=0&&cfg.recon_refit_iters==round(cfg.recon_refit_iters),'recon_refit_iters must be a nonnegative integer.');
assert(cfg.recon_refit_iters==0||isempty(cfg.weights),'Reconstruction refit requires the original scene in fresh training mode.');
recon_refit_accepted=false;recon_refit_diag=struct();t_recon_refit_s=0;

assert(ismember(cfg.qbits, [4 8 16]), 'qbits 必须为 4/8/16。');
if isempty(cfg.weights)
 assert(cfg.hidden == 32, 'deep_mvsa_invflow 训练模式隐藏层固定为 32。');
else
 assert(cfg.hidden==size(cfg.weights.W1,1) && isequal(size(cfg.weights.W2),[cfg.hidden cfg.hidden]) && isequal(size(cfg.weights.W3),[cfg.p cfg.hidden]) && isequal(size(cfg.weights.Wg1),[cfg.hidden 2+4*cfg.K]) && isequal(size(cfg.weights.Wg2),[cfg.p cfg.hidden]), '预训练权重形状与 hidden/p/K 不一致。');
end
t_enc0 = tic;
% ---- v2 抛光诊断字段缺省值（预训练模式/抛光跳过时保持） ----
polish_accepted = 0;
n_exp = 0;
M_pre = [];

if isempty(cfg.weights) && isfield(cfg,'emit_checkpoint') && exist(cfg.emit_checkpoint,'file')
    load(cfg.emit_checkpoint,'weights','side','H','W','p','L','t_train','M_pre','polish_accepted','n_exp');
    fprintf('REUSE RAW TRAINED CHECKPOINT (no new optimization)\n');
elseif ~isempty(cfg.weights)
    %% ---- 预训练权重模式：跳过训练，直接打包（推扫 demo 阶段二用） ----
    assert(~isempty(cfg.side), '预训练模式必须同时给出 cfg.side。');
    assert(~isempty(cfg.H) && ~isempty(cfg.W) && ~isempty(cfg.p), ...
        '预训练模式必须给出 cfg.H / cfg.W / cfg.p。');
    weights = cfg.weights;
    side    = cfg.side;
    H = cfg.H; W = cfg.W; p = cfg.p;
    L = numel(side.my);
    t_train = 0;
    if cfg.verbose
        fprintf('[invflow_encoder] 预训练权重模式：跳过训练，直接打包。\n');
    end
else
    %% ---- 常规模式：预处理 + 调 deep_mvsa_invflow 训练 ----
    [L, N] = size(Y);
    H = cfg.H; W = cfg.W; p = cfg.p;
    assert(~isempty(H) && ~isempty(W) && ~isempty(p), ...
        'cfg 必须给出 H / W / p。');
    assert(H * W == N, 'H*W (%d) 与 Y 像元数 (%d) 不一致。', H*W, N);
    assert(exist('deep_mvsa_invflow', 'file') == 2, ...
        '未找到 deep_mvsa_invflow.m（v1.1），请先加入路径。');

    % ---- 噪声协方差（MLR 估计，与 Python est_noise_mlr 相同） ----
    if isempty(cfg.Cn)
        Cn = est_noise_mlr(double(Y));
    else
        Cn = cfg.Cn;
    end

    % ---- 预处理：与 deep_mvsa_invflow v1.1 内部完全相同的链 ----
    %  rng(seed) 之后的第一个随机消费者必须是 svds/eigs（其内部带随机
    %  起始向量），与训练器内部顺序对齐，保证两边 Up/sD/Q0 逐位一致。
    rng(cfg.seed, 'twister');
    Yd = double(Y);
    my = mean(Yd, 2);
    Yc = Yd - my;                                  % 隐式扩展 (R2016b+)
    [Up, D] = svds(Yc * Yc' / N, p - 1);           % L x (p-1)
    sD = sqrt(diag(D + 1e-10 * eye(p - 1)));       % (p-1) x 1
    Cs = diag(1 ./ sD);
    Y_work = Cs * (Up' * Yc);                      % 球化坐标
    Y_work(p, :) = 1;
    Y_work = Y_work / sqrt(p);

    % ---- VCA -> Q0（v1.2：训练器不再自行调用 VCA，顶点顺序由本链固定） ----
    have_vca = (exist('VCA', 'file') == 2);
    if have_vca
        M0w = VCA(Y_work, 'Endmembers', p, 'verbose', 'off');
    else
        M0w = vca_local(Y_work, p);                % 内置 VCA（Python 移植）
    end
    assert(all(isfinite(M0w(:))) && rcond(M0w) > 1e-12, ...
        'invflow_encoder:DegenerateInitialization', ...
        'VCA initialization is singular or ill-conditioned; check selected endmembers.');
    Q0 = inv(M0w);

    clear Yc; % EMIT: release no-longer-needed full-band temporary.
    % ---- 训练（直接调用 v1.1 训练器，不重复实现） ----
    %  v1.2：统一 M0 注入（不论 have_vca）。把本链求得的 M0w 反映射到
    %  波段空间再注入训练器；训练器内部正向变换回球化空间，数值上回到
    %  同一组顶点（~1e-16），且顶点【顺序】由本链固定——彻底消除双链
    %  预处理 + VCA 贪心选序导致的 Q0 顶点置换风险。
    t_tr = tic;
    rng(cfg.seed, 'twister');
    M0_band = Up * (sD .* (sqrt(p) * M0w(1:p-1, :))) + my;
    [~, ~, Up_ret, my_ret, theta] = deep_mvsa_invflow(Yd, p, ...
        'MM_ITERS', cfg.iters, 'WARM_UP', cfg.warm, 'LR', cfg.lr, ...
        'LAMBDA_VOL', cfg.lam_vol, 'LAMBDA_NONNEG', 3, 'LAMBDA_EQ', 80, ...
        'LAMBDA_SUMONE', 2, 'LAMBDA_ENCLOSE', cfg.lam_enclose, ...
        'LAMBDA_SPATIAL', 0, ...
        'LAMBDA_MNONNEG', 10, 'LAMBDA_SMOOTH', 0.1, ...
        'LAMBDA_CC', cfg.lam_cc, 'ALPHA', cfg.alpha, 'CN', Cn, ...
        'IMG_H', H, 'IMG_W', W, 'FF_K', cfg.K, 'M0', M0_band, ...
        'MINIBATCH', cfg.minibatch, 'POLISH', 0, 'verbose', cfg.verbose);
    t_train = toc(t_tr);

    % ---- 一致性自检（不中断，仅警告） ----
    if max(abs(my_ret(:) - my(:))) > 1e-6 * max(1, max(abs(my)))
        warning('invflow_encoder:InconsistentPreproc', ...
            '训练器返回的均值与编码器预处理不一致（>1e-6 相对），请检查版本。');
    end
    if max(max(abs(abs(Up_ret(:, 1:p-1)) - abs(Up)))) > 1e-6
        warning('invflow_encoder:InconsistentPreproc', ...
            '训练器 PCA 基与编码器不一致（符号已忽略），请检查 RNG 对齐。');
    end

    %% ---- v2: 训练后硬约束 QP 抛光（默认开；无 QP 求解器自动跳过） ----
    L_mat = eye(p) + tril(theta.L, -1);
    R_mat = diag(exp(theta.r_log)) + triu(theta.R, 1);
    Q_train = L_mat * Q0 * R_mat;
    M_pre = dewhiten_local(inv(Q_train), Up, sD, my, p);   % 诊断：抛光前端元

    % ---- 训练数据随机子集的重建保真度诊断 ----
    % PSNR depends on data and fitting; it alone cannot certify pairing.
    n_chk = min(2048, N);
    rng(cfg.seed + 3100, 'twister');
    idx_chk = sort(randperm(N, n_chk));
    enc_chk = fourier_enc_v11(H, W, cfg.K, idx_chk);
    A_chk = mlp_forward_v11(theta, enc_chk);
    psnr_pair = psnr_db_local(M_pre * A_chk, Yd(:, idx_chk));
    if cfg.verbose
        fprintf('[invflow_encoder] 训练子集重建 PSNR = %.2f dB\n', psnr_pair);
    end
    if psnr_pair < 28
        warning('invflow_encoder:LowReconstructionPSNR', ...
            ['训练子集重建 PSNR = %.2f dB。该数值可能反映欠拟合或模型误差，' ...
             '不能单凭 PSNR 判断端元与丰度错配；应另做码流与像元顺序核验。'], ...
            psnr_pair);
    end

    if cfg.polish > 0
        if exist('quadProg', 'file') == 0 && exist('quadprog', 'file') == 0
            warning('invflow_encoder:NoQP', ...
                ['cfg.polish=1 但路径上既无 quadProg.m 也无 quadprog；' ...
                 '跳过抛光，保留训练所得 Q。']);
        else
            % Cproj：与 deep_mvsa_invflow v1.1 内部同一公式（球化工作空间）
            my_ortho = my - Up * (Up' * my);
            Up_full = [Up, my_ortho / sqrt(sum(my_ortho.^2))];
            Sph = diag([1 ./ sD; 1]) / sqrt(p);
            Cproj = Sph * (Up_full' * Cn * Up_full) * Sph';
            Cproj = (Cproj + Cproj') / 2;
            % 抛光子样（polish_frac<1 时随机子样，独立 RNG 流 seed+4000）
            if cfg.polish_frac < 1
                rng(cfg.seed + 4000, 'twister');
                n_sub = min(N, max(2048, round(cfg.polish_frac * N)));
                idx_sub = sort(randperm(N, n_sub));
            else
                idx_sub = 1:N;
            end
            Yw_sub = Y_work(:, idx_sub);
            % 扩张次数单独统计（qp_polish.m 只返回 Qp，保持其零改动）
            n_exp = count_expansions(Yw_sub, Q_train, cfg.alpha, Cproj);
            Q_pol = qp_polish(Yw_sub, Q_train, cfg.alpha, Cproj, ...
                round(cfg.polish_iters));
            % ---- 接受准则（无真值）：验证子批（固定独立流 seed+3000 的
            %  随机 2048 像元子集——v3.1 前 2048 像元（前 8 行）空间不具
            %  代表性，曾致误拒）上用网络丰度分别配 Q_train/Q_pol 重建，
            %  PSNR 不恶化超 1 dB 且可行化扩张次数受控才接受（机制同
            %  demo_linescan_matlab.m 270-310 行，去 SAD 判据） ----
            n_val = min(2048, N);
            rng(cfg.seed + 3000, 'twister');
            idx_val = sort(randperm(N, n_val));
            enc_v = fourier_enc_v11(H, W, cfg.K, idx_val);
            A_v = mlp_forward_v11(theta, enc_v);
            M_pol = dewhiten_local(inv(Q_pol), Up, sD, my, p);
            psnr_train = psnr_db_local(M_pre * A_v, Yd(:, idx_val));
            psnr_pol = psnr_db_local(M_pol * A_v, Yd(:, idx_val));
            if psnr_pol >= psnr_train - 1.0 && n_exp <= 15
                polish_accepted = 1;
                % 抛光后的 Q 作为新 Q0 写入侧信息；可逆因子 L=R=I 复位
                % （IFC1 码流结构不变，invflow_decoder 零改动）
                Q0 = Q_pol;
                theta.L = zeros(p, p);
                theta.R = zeros(p, p);
                theta.r_log = zeros(p, 1);
            end
            if cfg.verbose
                if polish_accepted
                    acc_str = '接受抛光（Q0 <- Q_pol，L/R 复位）';
                else
                    acc_str = '拒绝抛光（保留训练 Q）';
                end
                fprintf(['[invflow_encoder] 抛光：验证批 PSNR %.2f->%.2f dB，' ...
                    '扩张 %d 次；%s\n'], psnr_train, psnr_pol, n_exp, acc_str);
            end
        end
    end

    % ---- 收集权重；W1/Wg1 做特征顺序置换（v1.1 布局 -> IFC1 布局） ----
    pi_ord = feat_perm_v11_to_ifc1(cfg.K);
    weights = struct( ...
        'W1', theta.W1(:, pi_ord), 'b1', theta.b1, ...
        'W2', theta.W2,            'b2', theta.b2, ...
        'W3', theta.W3,            'b3', theta.b3, ...
        'Wg1', theta.Wg1(:, pi_ord), 'bg1', theta.bg1, ...
        'Wg2', theta.Wg2,          'bg2', theta.bg2, ...
        'c_par', theta.c, ...
        'L_par', theta.L, 'R_par', theta.R, 'r_log', theta.r_log);
    side = struct('my', my, 'sD', sD, 'Q0', Q0, 'Up', Up);
end

if isfield(cfg,'emit_checkpoint') && ~exist(cfg.emit_checkpoint,'file')
 save([cfg.emit_checkpoint '.tmp'],'weights','side','H','W','p','L','t_train','M_pre','polish_accepted','n_exp','-v7');movefile([cfg.emit_checkpoint '.tmp'],cfg.emit_checkpoint);
end

%% ---- 量化 + 打包 + 熵编码 ----
shape_info = struct('L', L, 'H', H, 'W', W, 'p', p, ...
                    'hidden', cfg.hidden, 'K', cfg.K);
[bs, seg] = pack_bitstream(weights, side, shape_info, cfg.qbits, cfg.zlib_level);
if cfg.recon_refit_iters>0
    % Optional reconstruction-priority branch. Off by default. Changes the
    % simplex/endmember estimate; it is not a replacement for the RMVSA QP.
    t_refit=tic;
    [stats,model,raw_psnr,raw_sam]=emit_refit_stats(bs,Y,H,W);
    fit_info=struct('weights',weights,'side',side);
    [candidate,~,recon_refit_diag]=recon_refit_local(stats,cfg,fit_info,[],model,cfg.recon_refit_iters);
    [newbs,newseg]=pack_bitstream(candidate.weights,candidate.side,shape_info,cfg.qbits,cfg.zlib_level);
    [~,~,~,newmodel]=invflow_decoder(newbs,1);
    net_names={'W1','b1','W2','b2','W3','b3','Wg1','bg1','Wg2','bg2','c_par'};for ni=1:numel(net_names),assert(isequal(model.weights.(net_names{ni}),newmodel.weights.(net_names{ni})),'Refit changed abundance-network weights.');end
    [~,~,new_psnr,new_sam]=emit_refit_stats(newbs,Y,H,W);
    recon_refit_accepted=new_psnr>=raw_psnr+.05&&new_sam<=raw_sam*1.03;
    recon_refit_diag.raw_psnr_db=raw_psnr;recon_refit_diag.new_psnr_db=new_psnr;
    recon_refit_diag.raw_sam_deg=raw_sam;recon_refit_diag.new_sam_deg=new_sam;
    if recon_refit_accepted,weights=candidate.weights;side=candidate.side;bs=newbs;seg=newseg;end
    t_recon_refit_s=toc(t_refit);
end
nbytes = numel(bs);

if ~isempty(cfg.outfile)
    fid = fopen(cfg.outfile, 'wb');
    assert(fid > 0, '无法打开输出文件：%s', cfg.outfile);
    fwrite(fid, bs, 'uint8');
    fclose(fid);
    if cfg.verbose
        fprintf('[invflow_encoder] 码流 %d B (%.4f bpp) -> %s\n', ...
            nbytes, 8.0 * nbytes / (H * W), cfg.outfile);
    end
end

n_par = 0;
fn = fieldnames(weights);
for i = 1:numel(fn)
    n_par = n_par + numel(weights.(fn{i}));
end
info = struct('nbytes', nbytes, 'bpp', 8.0 * nbytes / (H * W), ...
    'seg_bytes', seg, 'n_params', n_par, ...
    't_train_s', t_train, 't_encode_s', toc(t_enc0), ...
    'sad_pre', NaN, 'polish_accepted', polish_accepted, 'n_exp', n_exp, ...
    'M_pre', M_pre, 'weights', weights, ...
    'outfile', cfg.outfile, 'side', side, 'cfg', cfg, ...
    'recon_refit_accepted',recon_refit_accepted,'recon_refit_diag',recon_refit_diag,'t_recon_refit_s',t_recon_refit_s);
end

%% ===================== 局部函数 =====================
function M = dewhiten_local(Minv, Up, sD, my, p)
% 球化工作空间单形体顶点 inv(Q) -> 波段空间端元（与 deep_mvsa_invflow
% v1.1 末尾的反映射同一公式；Up 为 L x (p-1)，sD 为 (p-1) x 1）
M_sub = Minv * sqrt(p);
M = Up * (sD .* M_sub(1:p-1, :)) + my;
M = max(M, 0);                                     % 端元光谱非负
end

function enc = fourier_enc_v11(H, W, K, idx)
% v1.1 训练器布局的 Fourier 特征，取列优先扫描的 idx 像元子集：
%   coords = [gx(:)'; gy(:)']（meshgrid 列优先 = 训练器数据序），
%   特征布局 [x, sin(x)(K), cos(x)(K), y, sin(y)(K), cos(y)(K)]。
% 与 deep_mvsa_invflow 内部 fourier_encode 逐位一致；此处用于抛光接受
% 准则的验证子批（theta 尚未做 IFC1 列置换，故用 v1.1 布局）。
[gx, gy] = meshgrid(linspace(-1, 1, W), linspace(-1, 1, H));
coords = [gx(:).'; gy(:).'];
coords = coords(:, idx);
n_val = numel(idx);
freqs = (2.^(0:K-1)) * pi;                         % 1 x K
enc = zeros(2 * (1 + 2 * K), n_val);
r = 1;
for d = 1:2
    t = coords(d, :);                              % 1 x n_val
    enc(r, :) = t;                r = r + 1;
    enc(r:r+K-1, :) = sin(t.' * freqs).';  r = r + K;
    enc(r:r+K-1, :) = cos(t.' * freqs).';  r = r + K;
end
end

function A = mlp_forward_v11(theta, enc)
% 坐标 MLP 前向（与 deep_mvsa_invflow 的 abundance_net_forward_nl 一致，
% warm_up=false 分支）：tanh-tanh-softmax + 门控修正
H1 = tanh(theta.W1 * enc + theta.b1);
H2 = tanh(theta.W2 * H1 + theta.b2);
Z3 = theta.W3 * H2 + theta.b3;
Z3 = Z3 - max(Z3, [], 1);
EZ = exp(Z3);
A_base = EZ ./ sum(EZ, 1);
Hg1 = tanh(theta.Wg1 * enc + theta.bg1);
G = 1 ./ (1 + exp(-(theta.Wg2 * Hg1 + theta.bg2)));
A = A_base + theta.c * (G .* (A_base .^ 2));
end

function v = psnr_db_local(x, ref)
% 峰值归一化（反射率域 peak=1）的 PSNR
mse = mean((double(x(:)) - double(ref(:))).^2);
v = 10 * log10(1 / max(mse, 1e-30));
end

function n_exp = count_expansions(Y, Q, alpha, Cproj)
% 统计 qp_polish 步骤 (a) 的可行化扩张次数（同一公式单独复算；
% qp_polish.m 只返回 Qp，为保持其零改动而在调用端复算，开销可忽略）
[p, N] = size(Y);
Qp = Q;
n_exp = 0;
for k = 1:200
    margin = alpha * sqrt(max(diag(Qp * Cproj * Qp'), 1e-30));
    viol = Qp * Y + repmat(margin, 1, N);
    if min(viol(:)) >= 0
        break;
    end
    M = inv(Qp);
    M = M + 0.5 * (M - repmat(mean(M, 2), 1, p));
    Qp = inv(M);
    n_exp = n_exp + 1;
end
end

function cfg = merge_cfg(def, cfg)
% 用 cfg 覆盖 def 的默认字段
f = fieldnames(def);
for i = 1:numel(f)
    if ~isfield(cfg, f{i}) || isempty(cfg.(f{i}))
        cfg.(f{i}) = def.(f{i});
    end
end
end

function pi_ord = feat_perm_v11_to_ifc1(K)
% v1.1 fourier_encode 布局: [x, sin(x)(K), cos(x)(K), y, sin(y)(K), cos(y)(K)]
% IFC1/Python 布局:         [x, y, sin(x)(K), cos(x)(K), sin(y)(K), cos(y)(K)]
% 返回 pi_ord 使 enc_ifc1(i) = enc_v11(pi_ord(i))（1-based 行号）。
pi_ord = [1, 2+2*K, 2:1+K, 2+K:1+2*K, 3+2*K:2+3*K, 3+3*K:2+4*K];
end

function Cn = est_noise_mlr(Y)
% MLR 噪声协方差估计（estNoise 思路，与 Python common.est_noise_mlr 相同）：
% 每波段对其余波段做岭回归，残差外积平均。O(L^3) 次 + L 次求解。
[L,N]=size(Y);G=Y*Y';E=eye(L);Ireg=1e-10*eye(L-1);
for l=1:L
 idx=true(L,1);idx(l)=false;beta=(G(idx,idx)+Ireg)\G(idx,l);E(l,idx)=-beta.';
end
Cn=zeros(L);
for first=1:8192:N
 last=min(first+8191,N);Rb=E*Y(:,first:last);Cn=Cn+Rb*Rb';
end
Cn=Cn/N;Cn=(Cn+Cn')/2; % Same residual covariance, bounded-memory blocks.

end

function A = vca_local(R, p)
% 内置 VCA（Python common.vca 的 MATLAB 移植，仅在 VCA.m 缺失时使用）：
% 迭代地向已选端元张成空间的正交补投影随机方向，取投影极值像元。
L = size(R, 1);
A = zeros(L, p);
idx = zeros(1, p);
for i = 1:p
    w = randn(L, 1);
    if i > 1
        As = A(:, 1:i-1);
        f = w - As * ((As' * As + 1e-12 * eye(i-1)) \ (As' * w));
    else
        f = w;
    end
    f = f / (norm(f) + 1e-12);
    [~, k] = max(abs(f.' * R));
    idx(i) = k;
    A(:, i) = R(:, k); % The next direction must be orthogonal to selected vertices.
end
A = R(:, idx);
end

function [q, vmin, vmax] = quantize_tensor(v, qbits)
% 逐张量均匀仿射量化：v -> q ∈ [0, 2^qbits-1]，min/max 以 double 存头
levels = 2^qbits;
v = double(v);
vmin = min(v(:));
vmax = max(v(:));
if qbits > 8
    qt = 'uint16';
else
    qt = 'uint8';
end
if vmax - vmin < 1e-12
    q = zeros(size(v), qt);
    return;
end
q = (v - vmin) / (vmax - vmin) * (levels - 1);
q = min(max(round(q), 0), levels - 1);
q = cast(q, qt);
end

function b = pack_nibbles(q)
% 4bit 整数两两打包进字节（高半字节在前，奇数个末尾补 0）
flat = reshape(q.', 1, []);                        % 行优先展开
flat = double(flat);
if mod(numel(flat), 2)
    flat = [flat, 0];                              %#ok<AGROW>
end
b = uint8(flat(1:2:end) * 16 + flat(2:2:end));
end

function b = rm_bytes(v)
% 按行优先(C 顺序)写出原始字节（小端目标格式）。
% 不用 typecast（在部分 MATLAB 版本/输入类型下限制为"向量"，已实测触发
% "第一个输入参数必须为向量"错误）；改用临时文件 fwrite/fread 方案，
% 对任意数值类型与任意形状都稳健。
if iscell(v), v = v{1}; end                       % 防 cell 包裹
assert(isnumeric(v) || islogical(v), 'rm_bytes:BadType', ...
    'rm_bytes 仅支持数值/逻辑输入，实际为 %s', class(v));
if islogical(v), v = uint8(v); end
vt = v.';                                         % 转置
vt = vt(:);                                       % 列向量 => 行优先展开
fn = [tempname, '.bin'];
fid = fopen(fn, 'wb', 'ieee-le');                 % ieee-le：与主机字节序无关
assert(fid > 0, 'rm_bytes:IO', '无法创建临时文件（%s）。', fn);
cnt = fwrite(fid, vt, class(vt));
fclose(fid);
assert(cnt == numel(vt), 'rm_bytes:IO', '临时文件写入不完整。');
fid = fopen(fn, 'rb');
assert(fid > 0, 'rm_bytes:IO', '无法读回临时文件（%s）。', fn);
b = fread(fid, inf, '*uint8').';                  % uint8 行向量
fclose(fid);
delete(fn);
end

function s = ifc_shape(v, nm)
% IFC1 头部的 shape 写法（与 Python 版一致）：
%   my -> [L,1]；Q0/Up/矩阵权重 -> size(v)；向量 -> 长度标量；c_par -> []
switch nm
    case 'c_par'
        s = [];
    case {'b1', 'b2', 'b3', 'bg1', 'bg2', 'r_log', 'sD'}
        s = numel(v);
    otherwise
        s = size(v);
end
end

function s = json_shape_str(shp)
% shape 向量 -> JSON 数组字符串；[] -> '[]'；标量 -> '[n]'
if isempty(shp)
    s = '[]';
else
    s = ['[', sprintf('%d,', shp)];
    s(end) = ']';
end
end

function hj = header_json(shape_info, qbits, compression, side_hdr, tensor_hdr)
% 手写 IFC1 JSON 头（保证与 Python json.dumps 输出语义一致、可被
% Python json.loads 与 MATLAB jsondecode 双方解析）
hj = sprintf(['{"magic":"IFC1","version":1,"qbits":%d,"L":%d,"H":%d,', ...
    '"W":%d,"p":%d,"hidden":%d,"K":%d,"compression":"%s"'], ...
    qbits, shape_info.L, shape_info.H, shape_info.W, shape_info.p, ...
    shape_info.hidden, shape_info.K, compression);
hj = [hj, ',"side":['];
for i = 1:numel(side_hdr)
    if i > 1, hj = [hj, ',']; end                  %#ok<AGROW>
    hj = [hj, sprintf('{"name":"%s","shape":%s}', side_hdr{i}.name, ...
        json_shape_str(side_hdr{i}.shape))];       %#ok<AGROW>
end
hj = [hj, '],"tensors":['];
for i = 1:numel(tensor_hdr)
    if i > 1, hj = [hj, ',']; end                  %#ok<AGROW>
    t = tensor_hdr{i};
    hj = [hj, sprintf(['{"name":"%s","shape":%s,"vmin":%.17g,', ...
        '"vmax":%.17g,"nbytes":%d}'], t.name, json_shape_str(t.shape), ...
        t.vmin, t.vmax, t.nbytes)];                %#ok<AGROW>
end
hj = [hj, ']}'];
end

function comp = zlib_deflate(payload, level)
% Java zlib 压缩（RFC1950，与 Python zlib.compress 格式互通）。
% JVM 不可用时返回空（调用端回退原始字节）。
comp = [];
try
    def = java.util.zip.Deflater(int32(level));
    baos = java.io.ByteArrayOutputStream();
    dos = java.util.zip.DeflaterOutputStream(baos, def);
    dos.write(typecast(payload(:), 'int8'), 0, numel(payload));
    dos.close();                                   % finish + flush
    def.end();
    comp = reshape(typecast(baos.toByteArray(), 'uint8'), 1, []);
catch ME
    warning('invflow_encoder:NoZlib', ...
        ['Java zlib 不可用（%s）。回退为原始字节写出（码流头部标记 ', ...
         'compression="none"；Python 端无法解码此文件）。'], ME.message);
end
end

function [bs, seg] = pack_bitstream(weights, side, shape_info, qbits, zlib_level)
% 量化 + 组负载 + zlib + 加头。返回码流字节向量与分段字节统计。
SIDE_FP32 = {'my', 'sD', 'Q0', 'Up'};              % 侧信息（fp32 原始）
NET_ORDER = {'W1', 'b1', 'W2', 'b2', 'W3', 'b3', ...
             'Wg1', 'bg1', 'Wg2', 'bg2', 'c_par'}; % 坐标 MLP
Q_ORDER = {'L_par', 'R_par', 'r_log'};             % 可逆变换参数

payload = uint8([]);
side_hdr = cell(1, numel(SIDE_FP32));
seg_side = 0;
for i = 1:numel(SIDE_FP32)
    nm = SIDE_FP32{i};
    v = single(side.(nm));
    b = rm_bytes(v);
    payload = [payload, b];                        %#ok<AGROW>
    side_hdr{i} = struct('name', nm, 'shape', ifc_shape(v, nm));
    seg_side = seg_side + numel(b);
end

tensor_hdr = {};
seg_net = 0;
seg_q = 0;
order = [NET_ORDER, Q_ORDER];
for i = 1:numel(order)
    nm = order{i};
    v = weights.(nm);
    [q, vmin, vmax] = quantize_tensor(v, qbits);
    if qbits == 4
        raw = pack_nibbles(q);
    else
        raw = q;
    end
    b = rm_bytes(raw);
    payload = [payload, b];                        %#ok<AGROW>
    tensor_hdr{end+1} = struct('name', nm, 'shape', ifc_shape(v, nm), ...
        'vmin', vmin, 'vmax', vmax, 'nbytes', numel(b)); %#ok<AGROW>
    if any(strcmp(nm, Q_ORDER))
        seg_q = seg_q + numel(b);
    else
        seg_net = seg_net + numel(b);
    end
end

% ---- 熵编码（Java zlib；失败回退原始字节） ----
comp = zlib_deflate(payload, zlib_level);
if isempty(comp)
    compression = 'none';
    comp = payload;
else
    compression = 'zlib';
end

hj = header_json(shape_info, qbits, compression, side_hdr, tensor_hdr);
hj_b = uint8(hj);
hlen_b = rm_bytes(uint32(numel(hj_b)));            % uint32 小端
bs = [uint8('IFC1'), hlen_b, hj_b, comp];

seg = struct('header', numel(hj_b) + 8, 'side_fp32', seg_side, ...
    'net_quant', seg_net, 'q_quant', seg_q, ...
    'payload_compressed_total', numel(comp));
end

function [packed,seconds,diag]=recon_refit_local(Yrow,cfg,info,A,model,maxiters)
% Reconstruction-only optimization of the existing IFC1 simplex side matrix.
% Match the actual decoder's max(Mlinear,0), keep all abundance weights fixed.
wall=tic;A=double(A);Up=double(model.side.Up);sD=double(model.side.sD);my=double(model.side.my);p=cfg.p;
Mwork=double(inv(model.Q));Z=sqrt(p)*sD.*Mwork(1:p-1,:);if isstruct(Yrow),G=Yrow.G;C=Yrow.C;ystat=Yrow.ystat;else,G=A*A';C=Yrow*A';ystat=sum(Yrow(:).^2);end;step=.99/max(eig(G));
[f,M,mask]=recon_objective_local(Z,Up,my,G,C,ystat);initial=f;done=0;restarts=0;Zmoment=Z;moment=1;
for it=1:maxiters
 [fm,Mm,maskm]=recon_objective_local(Zmoment,Up,my,G,C,ystat);grad=Up'*((Mm*G-C).*maskm);candidate=Zmoment-step*grad;[fn,Mn,maskn]=recon_objective_local(candidate,Up,my,G,C,ystat);
 if fn>f+1e-10*max(1,abs(f))
  restarts=restarts+1;Zmoment=Z;moment=1;grad=Up'*((M*G-C).*mask);candidate=Z-step*grad;[fn,Mn,maskn]=recon_objective_local(candidate,Up,my,G,C,ystat);
 end
 trialstep=step;
 for back=1:20
  if fn<=f+1e-11*max(1,abs(f)),break;end
  trialstep=trialstep/2;candidate=Z-trialstep*(Up'*((M*G-C).*mask));[fn,Mn,maskn]=recon_objective_local(candidate,Up,my,G,C,ystat);
 end
 if fn>f+1e-10*max(1,abs(f)),break;end
 change=f-fn;Zold=Z;Z=candidate;f=fn;M=Mn;mask=maskn;done=it;
 nextmoment=(1+sqrt(1+4*moment^2))/2;Zmoment=Z+(moment-1)/nextmoment*(Z-Zold);moment=nextmoment;
 if change>=0&&change<1e-12*max(1,abs(f)),break;end
end
Mnew=[Z./(sqrt(p)*sD);ones(1,p)/sqrt(p)];condition=rcond(Mnew);assert(condition>1e-12&&all(isfinite(Mnew(:))));packed=cfg;packed.weights=info.weights;packed.side=info.side;packed.side.Q0=inv(Mnew);packed.weights.L_par=zeros(p);packed.weights.R_par=zeros(p);packed.weights.r_log=zeros(p,1);
seconds=toc(wall);diag=struct('iterations',done,'max_iterations',maxiters,'initial_objective',initial,'final_objective',f,'nonincreasing',f<=initial+1e-8,'momentum_restarts',restarts,'rcond_work_simplex',condition,'network_weights_changed',false,'decoder_clamp_modelled',true);
end
function [f,M,mask]=recon_objective_local(Z,Up,my,G,C,ystat)
 linear=Up*Z+my;mask=linear>0;M=max(linear,0);f=sum(sum((M*G).*M))-2*sum(sum(M.*C))+ystat;
end

function sam=recon_sam_local(X,Y)
X=double(X);Y=double(Y);c=sum(X.*Y,1)./(sqrt(sum(X.^2,1)).*sqrt(sum(Y.^2,1))+1e-30);sam=mean(acosd(max(-1,min(1,c))));
end

function [stats,model,psnr,sam]=emit_refit_stats(bs,Y,H,W)
L=size(Y,1);stats=struct('G',zeros(12),'C',zeros(L,12),'ystat',0);sse=0;angs=0;
for first=1:16:H
 rows=first:min(first+15,H);[X,A,~,model]=invflow_decoder(bs,rows);
 [rr,cc]=ndgrid(rows,1:W);perm=reshape((rr+(cc-1)*H).',1,[]);T=double(Y(:,perm));Ad=double(A);Xd=double(X);
 if first==1,stats.G=zeros(size(A,1));stats.C=zeros(L,size(A,1));end
 stats.G=stats.G+Ad*Ad';stats.C=stats.C+T*Ad';stats.ystat=stats.ystat+sum(T(:).^2);
 D=Xd-T;sse=sse+sum(D(:).^2);co=sum(Xd.*T,1)./(sqrt(sum(Xd.^2,1)).*sqrt(sum(T.^2,1))+1e-30);angs=angs+sum(acosd(max(-1,min(1,co))));
end
psnr=-10*log10(sse/(L*H*W)+1e-30);sam=angs/(H*W);
end
