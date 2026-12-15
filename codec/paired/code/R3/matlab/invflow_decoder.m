function [X_hat, A, M, model] = invflow_decoder(ifc_path, rows)
%% invflow_decoder — DeepRMVSA-InvFlow 解码器（地面端），纯基础 MATLAB
%  =====================================================================
%  用法：
%    [X_hat, A, M] = invflow_decoder(ifc_path)          % 解整景
%    [X_hat, A, M] = invflow_decoder(ifc_path, rows)    % 只解指定行(ROI)
%    [X_hat, A, M, model] = invflow_decoder(...)        % 附加导出模型
%      ifc_path : .ifc 文件路径，或 uint8 IFC1 码流向量
%      rows     : 行号向量（1-based，1..H）；缺省 [] = 全部行
%      X_hat    : L x n 重建光谱（n = numel(rows)*W 或 H*W）
%      A        : p x n 丰度（坐标 MLP 前向输出，含门控修正）
%      M        : L x p 光谱域端元（非负投影后）
%      model    : struct(weights, side, header, Q, M)，供推扫 demo
%                 复用做逐行前向（避免每行重新解包码流）
%
%  流程：读文件 -> 校验魔数 -> 解 JSON 头（jsondecode，基础 MATLAB
%    R2016b+）-> Java zlib 解压负载 -> 反量化 -> 重建行优先 Fourier
%    特征 -> MLP 前向（tanh-tanh-softmax + 门控分支
%    A = A_base + c*G.*A_base.^2，与 deep_mvsa_invflow 使用同一数学公式并在
%    预注册容差内核验）-> 由 Q = (I+tril(L,-1)) * Q0 * (diag(exp(r_log))+triu(R,1))
%    得 M_sub = Q^{-1}，经 PCA 基/尺度/均值映射回光谱域 -> X_hat = M*A。
%
%  依赖：仅基础 MATLAB（R2016b+，隐式扩展 + jsondecode）+ 内置 JVM
%    （Java zlib 解压；compression="none" 的码流不需要 JVM）。
%    不需要深度学习/优化/统计工具箱。
%  =====================================================================

if nargin < 2, rows = []; end

%% ---- 读文件 + 解头 ----
if isa(ifc_path,'uint8')
    bs=reshape(ifc_path,1,[]); % In-memory IFC1 stream, same parser and output.
else
    fid = fopen(ifc_path, 'rb');
    assert(fid > 0, '无法打开码流文件：%s', ifc_path);
    bs = fread(fid, inf, '*uint8').';
    fclose(fid);
end
assert(numel(bs) >= 9, '文件太短，不是合法 IFC1 码流。');
assert(strcmp(char(bs(1:4)), 'IFC1'), '码流魔数不匹配（应为 IFC1）。');
hlen = double(le_scalar(bs(5:8), 'uint32'));
hj = char(bs(9:8+hlen));
header = jsondecode(hj);
rest = bs(9+hlen:end);

%% ---- 解压负载 ----
if isfield(header, 'compression') && strcmp(header.compression, 'none')
    payload = rest;                                % 无压缩回退
else
    payload = zlib_inflate(rest);                  % Java zlib (RFC1950)
end

%% ---- 解侧信息（fp32 行优先） ----
side = struct();
off = 1;
for i = 1:numel(header.side)
    s = header.side(i);
    shp = get_shape(s.shape);
    n = shp2numel(shp);
    raw = payload(off:off+4*n-1);
    off = off + 4*n;
    v = le_array(raw, 'single');
    side.(matlab.lang.makeValidName(s.name)) = rm_reshape(v, shp);
end

%% ---- 解量化张量并反量化 ----
qbits = header.qbits;
levels = 2^qbits;
w = struct();
for i = 1:numel(header.tensors)
    t = header.tensors(i);
    shp = get_shape(t.shape);
    n = shp2numel(shp);
    nb = t.nbytes;
    raw = payload(off:off+nb-1);
    off = off + nb;
    if qbits == 4
        % 半字节解包：高半字节在前
        q = zeros(1, 2 * numel(raw));
        q(1:2:end) = bitshift(raw, -4);
        q(2:2:end) = bitand(raw, 15);
        q = q(1:n);
    elseif qbits == 8
        q = raw;
    else                                            % q16
        q = le_array(raw, 'uint16');
    end
    q = double(q);
    if t.vmax - t.vmin < 1e-12
        v = repmat(t.vmin, 1, n);
    else
        v = t.vmin + q / (levels - 1) * (t.vmax - t.vmin);
    end
    w.(matlab.lang.makeValidName(t.name)) = single(rm_reshape(v, shp));
end
assert(off - 1 == numel(payload), '负载长度不一致（码流损坏？）。');

%% ---- 可逆变换 -> 光谱域端元 ----
p = header.p;
Lm = eye(p) + tril(w.L_par, -1);                   % 单位下三角
Rm = diag(exp(w.r_log)) + triu(w.R_par, 1);        % 正对角上三角
Q = Lm * side.Q0 * Rm;
try
    M_sub = inv(Q);
catch
    % 防御：量化/病态导致的数值奇异（正常配置不应触发）
    M_sub = pinv(Q);
end
% 球化坐标 -> 波段空间（dewhiten_M，与训练器反映射一致）
M_raw = side.Up * (side.sD .* (sqrt(p) * M_sub(1:p-1, :))) + side.my;
M = max(M_raw, 0);                                     % 端元非负投影

%% ---- 坐标 Fourier 特征（IFC1/Python 行优先布局）+ MLP 前向 ----
enc = fourier_enc_ifc1(header.H, header.W, header.K, rows);
A = mlp_forward(w, enc);
X_hat = M * A;

if nargout >= 4
    model = struct('weights', w, 'side', side, 'header', header, ...
                   'Q', Q, 'M', M, 'M_raw', M_raw);
end
end

%% ===================== 局部函数 =====================
function shp = get_shape(s)
% jsondecode 的 shape 字段统一为行向量；[] 保持空；标量保持标量
if isempty(s)
    shp = [];
else
    shp = double(s(:)).';
end
end

function n = shp2numel(shp)
% shape -> 元素数（[] 视为标量 1）
if isempty(shp)
    n = 1;
else
    n = prod(shp);
end
end

function A = rm_reshape(v, shp)
% 行优先(C 顺序)字节流 -> MATLAB 列优先数组：
%   []      -> 标量；[n]/[n,1] -> 列向量；[r,c] -> r x c 矩阵
v = v(:);
if isempty(shp)
    A = v(1);
elseif isscalar(shp) || (numel(shp) == 2 && shp(2) == 1)
    A = v;
else
    A = reshape(v, shp(2), shp(1)).';             % 先按列优先填转置形状
end
end

function x = le_scalar(raw, cls)
% 小端字节 -> 标量（大端机器先交换字节序）
x = typecast(uint8(raw(:)), cls);
[~, ~, endian] = computer;
if endian == 'B' && ~strcmp(cls, 'uint8')
    x = swapbytes(x);
end
x = x(1);
end

function v = le_array(raw, cls)
% 小端字节 -> 数值向量（行向量，大端机器先交换字节序）
v = typecast(uint8(raw(:)), cls);
[~, ~, endian] = computer;
if endian == 'B' && ~strcmp(cls, 'uint8')
    v = swapbytes(v);
end
v = reshape(v, 1, []);
end

function payload = zlib_inflate(comp)
% Java zlib 解压，使用 Java ByteBuffer 分块读取，避免逐字节跨语言调用。
try
    bais = java.io.ByteArrayInputStream(typecast(uint8(comp(:)), 'int8'));
    iis = java.util.zip.InflaterInputStream(bais);
    baos = java.io.ByteArrayOutputStream();
    % Bulk Java channel read: ByteBuffer owns the buffer on the Java side.
    % Avoid passing a MATLAB array to InputStream.read (copy-back is unsafe).
    channel = java.nio.channels.Channels.newChannel(iis);
    buffer = java.nio.ByteBuffer.allocate(16384);
    while true
        nread = channel.read(buffer);
        if nread < 0,break;end
        if nread > 0,baos.write(buffer.array(),int32(0),int32(nread));end
        buffer.clear();
    end
    channel.close();
    iis.close();
    payload = reshape(typecast(baos.toByteArray(), 'uint8'), 1, []);
catch ME
    error('invflow_decoder:NoZlib', ...
        ['Java zlib 解压失败（%s）。若 MATLAB 以 -nojvm 启动，请改用 ', ...
         '带 JVM 的 MATLAB，或让编码端以 compression="none" 写出。'], ...
        ME.message);
end
end

function enc = fourier_enc_ifc1(H, W, K, rows)
% IFC1/Python 布局的坐标 Fourier 特征（行优先扫描）：
%   行 1      : x（列坐标，[-1,1]）
%   行 2      : y（行坐标，[-1,1]）
%   行 3..2+K : sin(x * 2^k*pi), k=0..K-1
%   行 3+K..2+2K : cos(x * 2^k*pi)
%   行 3+2K..2+3K: sin(y * 2^k*pi)
%   行 3+3K..2+4K: cos(y * 2^k*pi)
% rows=[] 生成整景（n = H*W）；否则只生成指定行（n = numel(rows)*W）。
if isempty(rows)
    rows = 1:H;
end
[Gx, Gy] = meshgrid(linspace(-1, 1, W), linspace(-1, 1, H));
Gx = Gx(rows, :);
Gy = Gy(rows, :);
% v3.2 修复：行优先扫描序（x 快变）须先转置再展开——meshgrid 矩阵
% 直接 (:) 展开是列优先（y 快变），与 IFC1/Python ravel 约定相反。
% 修复后与 Python common.py 的 gx.ravel()（C 序行优先）逐位一致。
coords = [reshape(Gx.', 1, []); reshape(Gy.', 1, [])];
freqs = (2.^(0:K-1)) * pi;                          % 1 x K
enc = zeros(2 + 4*K, size(coords, 2));
enc(1, :) = coords(1, :);
enc(2, :) = coords(2, :);
r = 3;
for d = 1:2
    t = coords(d, :);
    enc(r:r+K-1, :) = sin(t.' * freqs).';  r = r + K;
    enc(r:r+K-1, :) = cos(t.' * freqs).';  r = r + K;
end
end

function A = mlp_forward(w, enc)
% 坐标 MLP 前向（与 deep_mvsa_invflow 同一公式，在预注册容差内核验）：
%   tanh -> tanh -> 数值稳定 softmax = A_base
%   门控分支 tanh -> sigmoid = G
%   A = A_base + c * G .* A_base.^2
Hh = tanh(w.W1 * enc + w.b1);
Hh = tanh(w.W2 * Hh + w.b2);
Z = w.W3 * Hh + w.b3;
Z = Z - max(Z, [], 1);                              % 数值稳定 softmax
E = exp(Z);
A_base = E ./ sum(E, 1);
Zg = w.Wg2 * tanh(w.Wg1 * enc + w.bg1) + w.bg2;
G = 1 ./ (1 + exp(-Zg));
A = A_base + w.c_par * (G .* (A_base .^ 2));
end
