function Qp = qp_polish(Y, Q, alpha, Cproj, iters)
%% qp_polish: 硬约束 QP 抛光（RMVSA 内核，任意工作/球化坐标系）
%  ---------------------------------------------------------------------
%  从初始单形体 Q 出发，在（球化）工作空间中执行少量 RMVSA 式
%  硬机会约束 QP 迭代，把软罚训练得到的解"抛光"到硬约束可行域的
%  边界上。逻辑与经过实验验证的 Python 参考实现
%  （demo_E1_synthetic.py 中的 qp_polish）一致。
%
%  输入：
%    Y      - p x N  工作空间（球化/投影）数据矩阵
%    Q      - p x p  初始单形体（行 = 半空间法向），通常来自
%                    deep_mvsa_invflow 训练结果
%    alpha  - 机会约束置信参数（RMVSA 论文默认 0.05）
%    Cproj  - p x p  投影/球化后的噪声协方差
%    iters  - QP 迭代次数（默认 3）
%
%  输出：
%    Qp     - p x p  抛光后的单形体（满足 Qp*Y >= -alpha*sqrt(diag)）
%
%  步骤：
%    (a) 可行化扩张：QP 只有在可行起点下才有意义，因此先把单形体
%        沿质心方向外扩  M <- M + 0.5*(M - mean(M,2)), Q = inv(M)，
%        直到对所有像元满足机会约束
%            Q(i,:)*Y(:,n) >= -alpha*sqrt(Q(i,:)*Cproj*Q(i,:)')
%        最多 200 次扩张（与 Python 参考一致）。
%    (b) RMVSA 式 QP 迭代（调用约定与 rmvsa_LiAlex.m 完全一致）：
%            min_q  1/2 q'H q + f'q
%            s.t.   vec(Q*Y) >= repmat(b,N,1)     （线性化硬机会约束）
%                   kron(eye(p),ones(1,p))*q = qm  （仿射集等式）
%        其中 g = -inv(Q)' 是 -log|det Q| 的梯度，H = mu*I + diag(g.^2)
%        为其对角二次逼近，f = g - H*q0，b_i = -alpha*sqrt(q_i'Cproj q_i)
%        由当前 Q 计算（线性化）。优先调用组内 quadProg.m：
%            q = quadProg(H, f, Y, bI, E, qm, q0);
%        若不在路径上则回退到 MATLAB 优化工具箱 quadprog（稀疏 kron
%        约束矩阵）。每次 QP 之后做 RMVSA 式对分线搜索（最多 20 次
%        折半），并用相对终止容差 tol_f = 1e-2 提前退出。
%
%  注意：约束矩阵规模为 (N*p) x p^2，仅适合 tile / 中等规模数据；
%        大场景请先分块或在代表性子集上抛光。
%  ---------------------------------------------------------------------

if nargin < 5 || isempty(iters), iters = 3; end
[p, N] = size(Y);
mu = 1e-6;          % 二次逼近正则（与 rmvsa_LiAlex 默认一致）
tol_f = 1e-2;       % 相对终止容差（与 rmvsa_LiAlex 默认一致）
Qp = Q;

if exist('quadProg','file') == 0 && exist('quadprog','file') == 0
    error('qp_polish:NoQP', ...
        '未找到 quadProg.m 或 quadprog，无法执行 QP 抛光。');
end

%% ---- (a) 可行化扩张：外扩单形体直到硬机会约束全部满足 ----
n_expand = 0;
for k = 1:200
    margin = alpha * sqrt(max(diag(Qp*Cproj*Qp'), 1e-30));  % p x 1 边距
    viol = Qp*Y + repmat(margin, 1, N);                     % p x N 违约量
    if min(viol(:)) >= 0
        break;                                              % 已可行
    end
    M = inv(Qp);
    M = M + 0.5*(M - repmat(mean(M,2), 1, p));              % 列方向外扩
    Qp = inv(M);
    n_expand = n_expand + 1;
end
if n_expand >= 200
    warning('qp_polish:NotFeasible', ...
        '200 次扩张后仍不可行，继续 QP（结果可能不可靠）。');
elseif n_expand > 0
    fprintf('  [qp_polish] 可行化扩张 %d 次\n', n_expand);
end

%% ---- (b) RMVSA 式 QP 迭代 ----
E  = kron(eye(p), ones(1,p));                 % p x p^2 等式矩阵
qm = (Y*Y') \ (Y*ones(N,1));                  % p x 1 等式右端
[~, qp_file_name] = fileparts(which('quadProg'));
use_group_qp = strcmp(qp_file_name, 'quadProg'); % Windows may resolve this name to quadprog.m.
f_back = inf; fn = inf;

for it = 1:iters
    Minv = inv(Qp);
    g = -Minv'; g = g(:);                     % -log|det Q| 的梯度
    H = mu*eye(p*p) + diag(g.^2);             % 对角二次逼近
    q0 = Qp(:);
    f = g - H*q0;
    % 机会约束边距（用当前 Q 线性化）
    b = -alpha * sqrt(max(diag(Qp*Cproj*Qp'), 1e-30));
    f0 = -log(abs(det(Qp)) + 1e-30);

    if use_group_qp
        % 组内 quadProg.m：与 rmvsa_LiAlex.m 完全相同的调用约定
        bI = repmat(b, N, 1);                 % Np x 1
        q = quadProg(H, f, Y, bI, E, qm, q0);
    else
        % 回退：MATLAB quadprog。vec(Q*Y) = kron(Y',eye(p))*Q(:)
        Ain = -kron(Y', speye(p));            % Sparse (Np) x p^2 inequalities; avoid dense QP factorization.
        opts = optimoptions('quadprog', 'Display', 'off');
        % quadprog selects its linear solver from H, not from Ain.
        q = quadprog(sparse(H), f, Ain, -repmat(b, N, 1), E, qm, [], [], q0, opts);
    end
    Qn = reshape(q, p, p);
    fn = -log(abs(det(Qn)) + 1e-30);

    % RMVSA 对分线搜索：保证 -log|det Q| 不上升
    Q0l = Qp; cnt = 0;
    while f0 < fn && cnt < 20
        Qn = (Qn + Q0l)/2;
        fn = -log(abs(det(Qn)) + 1e-30);
        cnt = cnt + 1;
    end
    Qp = Qn;
    fprintf('  [qp_polish] QP %d/%d, f0 = %.4f, f = %.4f\n', it, iters, f0, fn);

    % 相对终止测试
    if abs((f_back - fn)/(abs(fn) + 1e-30)) < tol_f
        break;
    end
    f_back = fn;
end
end
