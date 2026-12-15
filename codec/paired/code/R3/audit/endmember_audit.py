#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
endmember_audit.py
==================
P3：物理非负端元审计（physical non-negativity audit）。

背景与口径（重要）
------------------
既有的非负约束分三层，本工具只审计第 3 层及其与第 2 层的差距：

  1. 训练软罚：旧 MATLAB 训练器已有 LAMBDA_MNONNEG=10（min(M,0)^2 软罚）
     与 LAMBDA_SMOOTH 平滑软罚 —— 训练并非完全无非负约束，但软罚不保证
     推理输出严格非负；
  2. 接收硬投影：R3 接收器在解码端元上执行 ``np.maximum(..., 0)``；
  3. 物理可识别性：非负 ≠ 物理有效，零端元/低覆盖端元不可识别。

因此本工具**不是**再新增一个非负投影，而是对"投影前 M_raw（可选）/ 投影后
M_projected（必需）"做审计：

  * 投影后矩阵 M 中是否仍残留负值 / 非有限值（若有，说明上游口径已变）；
  * 若提供 M_raw，量化被 ``np.maximum`` 截断的波段比例、幅值与能量占比，
    以及投影带来的相对变化（L2）；
  * 零范数端元（投影后全零，无法做库匹配/识别）；
  * 光谱平滑性（粗糙度）与异常波段标记（median-filter 残差的稳健 z 分数）；
  * 有效波长覆盖（有限值波段占比与覆盖范围）。

注意：非负 ≠ 物理有效；审计指标只是诊断，不构成任何物理正确性证明。
没有 M_raw 时，所有依赖投影前信息的字段输出 null —— 截断是不可逆的，
无法从投影后矩阵反推投影前的负值。

输入
----
  --m_projected PATH   .npy，投影后端元矩阵（必需）
  --m_raw PATH         .npy，投影前端元矩阵（可选，须与投影后同形）
  --wavelengths PATH   .npy，(L,) 波段中心波长 nm（必需）
  --layout {Lp,pL}     矩阵布局：Lp = (L 波段, p 端元)（默认）；pL = (p, L)
  --out_dir DIR        输出目录（默认 ./audit_out）
  --selftest           用明确标注的 synthetic software-only 数据自测

输出
----
  endmember_audit_per_endmember.csv   每端元一行
  endmember_audit_matrix.csv          全矩阵一行汇总
  endmember_audit.json                全量细节（含异常波段列表、hash、null 说明）

仅自测，不训练、不跑真实实验。
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

EPS = 1e-12
NEG_TOL = 1e-9          # 判定"负值"的容差（浮点噪声）
ZERO_NORM_RTOL = 1e-8   # 零范数判定：||m|| <= rtol * max_k ||m_k||
ROUGH_MEDIAN_K = 5      # median filter 窗口
ANOM_Z = 6.0            # 稳健 z 分数阈值
NO_RAW_NOTE = ("M_raw 未提供：np.maximum 截断不可逆，投影前的负值/截断信息"
               "无法从投影后矩阵反推，相关字段为 null")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_hash():
    try:
        return sha256_of(os.path.abspath(__file__))
    except Exception:
        return None


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def orient(M, layout):
    """返回 (L, p) 布局的矩阵。"""
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError(f'端元矩阵必须是二维，得到 shape={M.shape}')
    return M if layout == 'Lp' else M.T


def _robust_anomalies(waves, m_finite_mask, m):
    """median-filter 残差稳健 z 分数 > ANOM_Z 的波段 → 异常标记。
    返回 (anomalous_wavelengths list, roughness or None)。"""
    from scipy.ndimage import median_filter
    idx = np.where(m_finite_mask)[0]
    if idx.size < ROUGH_MEDIAN_K + 2:
        return [], None
    v = m[idx]
    med = median_filter(v, size=ROUGH_MEDIAN_K, mode='nearest')
    res = v - med
    mad = np.median(np.abs(res - np.median(res)))
    # 双重门限：稳健 z（抗噪声）与全局幅值 floor（抗"平滑曲线正常曲率
    # 被 MAD≈噪声 误判为异常"），取两者较大者。
    z_term = ANOM_Z * 1.4826 * mad
    abs_term = 0.05 * (np.percentile(np.abs(v), 95) + EPS)
    thresh = max(z_term, abs_term)
    anom_wl = [round(float(waves[idx[j]]), 3)
               for j in np.where(np.abs(res) > thresh)[0]]
    # 粗糙度：二阶差分均值 / 均值幅值（对有效段）
    if v.size >= 3 and np.abs(v).mean() > EPS:
        rough = float(np.abs(np.diff(v, n=2)).mean() / (np.abs(v).mean() + EPS))
    else:
        rough = None
    return anom_wl, rough


def audit_endmember(waves, m_p, m_r, zero_thresh):
    """审计单条端元。m_r 为 None 时投影前字段全 null。"""
    L = m_p.shape[0]
    rec = {}
    finite = np.isfinite(m_p)
    rec['n_bands'] = int(L)
    rec['n_nonfinite'] = int((~finite).sum())
    rec['valid_coverage_fraction'] = _r(finite.mean())
    if finite.any():
        rec['covered_wl_min_nm'] = _r(waves[finite].min(), 3)
        rec['covered_wl_max_nm'] = _r(waves[finite].max(), 3)
        v = m_p[finite]
        rec['min'] = _r(v.min())
        rec['max'] = _r(v.max())
        rec['l2_norm'] = _r(np.linalg.norm(v))
        rec['n_negative_projected'] = int((v < -NEG_TOL).sum())
        rec['negative_fraction_projected'] = _r((v < -NEG_TOL).mean())
        rec['zero_norm'] = bool(np.linalg.norm(m_p[np.isfinite(m_p)]) <= zero_thresh)
        anom_wl, rough = _robust_anomalies(waves, finite, m_p)
        rec['roughness'] = _r(rough)
        rec['anomalous_band_count'] = len(anom_wl)
        rec['anomalous_band_wavelengths_nm'] = anom_wl
    else:
        for k in ('min', 'max', 'l2_norm', 'roughness', 'covered_wl_min_nm',
                  'covered_wl_max_nm'):
            rec[k] = None
        rec['n_negative_projected'] = None
        rec['negative_fraction_projected'] = None
        rec['zero_norm'] = True
        rec['anomalous_band_count'] = None
        rec['anomalous_band_wavelengths_nm'] = []

    flags = []
    if rec['n_nonfinite'] > 0:
        flags.append('nonfinite_values')
    if rec['zero_norm']:
        flags.append('zero_norm_unidentifiable')
    if (rec['n_negative_projected'] or 0) > 0:
        flags.append('negative_values_after_projection')  # 上游口径异常
    if (rec['anomalous_band_count'] or 0) > 0:
        flags.append('anomalous_bands')
    if rec['valid_coverage_fraction'] is not None and rec['valid_coverage_fraction'] < 0.8:
        flags.append('low_wavelength_coverage')

    # ---- 依赖 M_raw 的字段（没有则 null，不可反推）----
    raw_keys = ('raw_min', 'raw_max', 'raw_negative_fraction',
                'raw_negative_energy_fraction', 'clipped_fraction',
                'clipped_mean_abs_magnitude', 'clipped_max_abs_magnitude',
                'l2_clip_relative_change')
    if m_r is None:
        for k in raw_keys:
            rec[k] = None
        rec['raw_fields_null_reason'] = NO_RAW_NOTE
    else:
        both = np.isfinite(m_r) & np.isfinite(m_p)
        if both.any():
            r, p = m_r[both], m_p[both]
            neg = r < -NEG_TOL
            rec['raw_min'] = _r(r.min())
            rec['raw_max'] = _r(r.max())
            rec['raw_negative_fraction'] = _r(neg.mean())
            denom = np.abs(r).sum() + EPS
            rec['raw_negative_energy_fraction'] = _r(np.abs(np.minimum(r, 0.0)).sum() / denom)
            rec['clipped_fraction'] = _r(neg.mean())  # raw<0 且被 max(.,0) 截断
            rec['clipped_mean_abs_magnitude'] = _r(np.abs(r[neg]).mean()) if neg.any() else 0.0
            rec['clipped_max_abs_magnitude'] = _r(np.abs(r[neg]).max()) if neg.any() else 0.0
            rec['l2_clip_relative_change'] = _r(np.linalg.norm(p - r) / (np.linalg.norm(r) + EPS))
            if neg.any():
                flags.append('values_clipped_by_projection')
            if float(np.linalg.norm(p - r) / (np.linalg.norm(r) + EPS)) > 0.5:
                flags.append('large_projection_distortion')
        else:
            for k in raw_keys:
                rec[k] = None
            rec['raw_fields_null_reason'] = 'raw 与 projected 无共同有限波段'
    rec['flags'] = flags
    return rec


def matrix_summary(waves, M_p, M_r, per):
    s = {}
    s['shape_Lp'] = list(M_p.shape)
    s['n_bands'] = int(M_p.shape[0])
    s['n_endmembers'] = int(M_p.shape[1])
    finite = np.isfinite(M_p)
    s['n_nonfinite_total'] = int((~finite).sum())
    s['valid_coverage_fraction'] = _r(finite.mean())
    s['min'] = _r(M_p[finite].min()) if finite.any() else None
    s['max'] = _r(M_p[finite].max()) if finite.any() else None
    s['negative_fraction_projected'] = _r((M_p[finite] < -NEG_TOL).mean()) if finite.any() else None
    s['zero_norm_endmember_indices'] = [i + 1 for i, r in enumerate(per) if r['zero_norm']]
    s['n_zero_norm_endmembers'] = len(s['zero_norm_endmember_indices'])
    if M_r is None:
        for k in ('raw_min', 'raw_negative_fraction', 'raw_negative_energy_fraction',
                  'clipped_fraction', 'l2_clip_relative_change'):
            s[k] = None
        s['raw_fields_null_reason'] = NO_RAW_NOTE
    else:
        both = np.isfinite(M_r) & np.isfinite(M_p)
        r, p = M_r[both], M_p[both]
        neg = r < -NEG_TOL
        s['raw_min'] = _r(r.min()) if r.size else None
        s['raw_negative_fraction'] = _r(neg.mean()) if r.size else None
        s['raw_negative_energy_fraction'] = _r(
            np.abs(np.minimum(r, 0.0)).sum() / (np.abs(r).sum() + EPS)) if r.size else None
        s['clipped_fraction'] = _r(neg.mean()) if r.size else None
        s['l2_clip_relative_change'] = _r(
            np.linalg.norm(p - r) / (np.linalg.norm(r) + EPS)) if r.size else None
    return s


def run_audit(m_projected_path, wavelengths_path, out_dir, layout='Lp', m_raw_path=None):
    os.makedirs(out_dir, exist_ok=True)
    M_p = orient(np.load(m_projected_path), layout)
    waves = np.asarray(np.load(wavelengths_path), dtype=float).ravel()
    if waves.shape[0] != M_p.shape[0]:
        raise ValueError(f'波长数 ({waves.shape[0]}) 与矩阵波段维 ({M_p.shape[0]}) 不一致；'
                         f'若矩阵是 (p, L) 请用 --layout pL')
    M_r = None
    if m_raw_path:
        M_r = orient(np.load(m_raw_path), layout)
        if M_r.shape != M_p.shape:
            raise ValueError(f'M_raw {M_r.shape} 与 M_projected {M_p.shape} 形状不一致')

    norms = np.linalg.norm(np.where(np.isfinite(M_p), M_p, 0.0), axis=0)
    zero_thresh = ZERO_NORM_RTOL * (norms.max() + EPS)
    per = [audit_endmember(waves, M_p[:, i], None if M_r is None else M_r[:, i],
                           zero_thresh)
           for i in range(M_p.shape[1])]
    for i, rec in enumerate(per):
        rec['endmember'] = i + 1
        rec['flags'] = ';'.join(rec['flags']) if rec['flags'] else 'ok'
    summ = matrix_summary(waves, M_p, M_r, per)

    import pandas as pd
    per_df = pd.DataFrame(per)
    per_df = per_df.drop(columns=['anomalous_band_wavelengths_nm',
                                  'raw_fields_null_reason'], errors='ignore')
    per_csv = os.path.join(out_dir, 'endmember_audit_per_endmember.csv')
    per_df.to_csv(per_csv, index=False)
    mat_df = pd.DataFrame([{k: v for k, v in summ.items()
                            if not isinstance(v, list)}])
    mat_df['zero_norm_endmember_indices'] = ';'.join(
        map(str, summ['zero_norm_endmember_indices']))
    mat_csv = os.path.join(out_dir, 'endmember_audit_matrix.csv')
    mat_df.to_csv(mat_csv, index=False)

    payload = {
        'tool': 'endmember_audit.py (P3)',
        'disclaimer': ['R3 接收器已执行 np.maximum(...,0)；本工具仅审计，不新增投影。',
                       '非负不等于物理有效；审计指标为诊断信息，不构成物理正确性证明。',
                       '库匹配（另见 usgs_matching.py）仅为描述性证据，不是 ground truth。'],
        'inputs': {
            'm_projected': {'path': os.path.abspath(m_projected_path),
                            'sha256': sha256_of(m_projected_path)},
            'm_raw': ({'path': os.path.abspath(m_raw_path),
                       'sha256': sha256_of(m_raw_path)} if m_raw_path else None),
            'wavelengths': {'path': os.path.abspath(wavelengths_path),
                            'sha256': sha256_of(wavelengths_path)},
            'layout_declared': layout,
        },
        'code_sha256': code_hash(),
        'matrix_summary': summ,
        'per_endmember': per,
    }
    json_path = os.path.join(out_dir, 'endmember_audit.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {'per_csv': per_csv, 'mat_csv': mat_csv, 'json': json_path,
            'per': per, 'summary': summ}


# ---------------------------------------------------------------- selftest
def selftest(out_dir):
    """synthetic software-only 数据：负值截断、零端元、非有限值、无 raw 的 null。"""
    import pandas as pd  # noqa: F401
    rng = np.random.default_rng(7)
    L, p = 120, 4
    waves = np.linspace(400, 2500, L)
    gauss = lambda c, w: np.exp(-((waves - c) / w) ** 2)
    M_raw = np.stack([
        0.5 + 0.4 * gauss(2200, 150),                       # 干净正谱
        0.3 + 0.3 * gauss(1000, 120) - 0.6 * gauss(1800, 150),  # 含负瓣→被截断
        -0.2 - 0.1 * gauss(1500, 200),                      # 全负→投影后零端元
        0.4 + 0.2 * gauss(800, 100),                        # 将注入 NaN 与尖峰
    ], axis=1) + rng.normal(0, 0.005, (L, p))
    M_raw[30, 3] = np.nan
    M_proj = np.maximum(M_raw, 0.0)
    M_proj[60, 3] = 5.0   # 注入异常尖峰波段

    d = os.path.join(out_dir, 'selftest_inputs')
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, 'M_raw_SYNTHETIC.npy'), M_raw)
    np.save(os.path.join(d, 'M_proj_SYNTHETIC.npy'), M_proj)
    np.save(os.path.join(d, 'waves_SYNTHETIC.npy'), waves)

    res = run_audit(os.path.join(d, 'M_proj_SYNTHETIC.npy'),
                    os.path.join(d, 'waves_SYNTHETIC.npy'),
                    os.path.join(out_dir, 'selftest_with_raw'),
                    m_raw_path=os.path.join(d, 'M_raw_SYNTHETIC.npy'))
    per = res['per']
    checks = []
    def ck(name, cond):
        checks.append((name, bool(cond)))

    ck('端元2截断比例>0', per[1]['clipped_fraction'] and per[1]['clipped_fraction'] > 0.05)
    ck('端元2投影后无负值', per[1]['n_negative_projected'] == 0)
    ck('端元2 raw 负能量占比>0', per[1]['raw_negative_energy_fraction'] > 0)
    ck('端元2 L2 截断相对变化>0', per[1]['l2_clip_relative_change'] > 0.01)
    ck('端元3 零范数被标记', per[2]['zero_norm'] and 'zero_norm_unidentifiable' in per[2]['flags'])
    ck('端元4 NaN 被计数', per[3]['n_nonfinite'] == 1)
    ck('端元4 尖峰波段被标记异常', any(abs(w - waves[60]) < 0.01
                                       for w in per[3]['anomalous_band_wavelengths_nm']))
    ck('干净端元1 无异常波段/零范数标记', per[0]['flags'] == 'ok')
    ck('矩阵级零端元列表正确', res['summary']['zero_norm_endmember_indices'] == [3])
    ck('矩阵级 raw 截断比例>0', res['summary']['clipped_fraction'] > 0)

    res2 = run_audit(os.path.join(d, 'M_proj_SYNTHETIC.npy'),
                     os.path.join(d, 'waves_SYNTHETIC.npy'),
                     os.path.join(out_dir, 'selftest_no_raw'))
    p2 = res2['per'][1]
    ck('无 raw 时 clipped_fraction 为 null', p2['clipped_fraction'] is None)
    ck('无 raw 时 L2 变化为 null', p2['l2_clip_relative_change'] is None)
    ck('无 raw 时附 null 原因', 'raw_fields_null_reason' in p2)
    ck('无 raw 时矩阵级 raw 字段为 null', res2['summary']['raw_min'] is None)

    # pL 布局一致性
    np.save(os.path.join(d, 'M_proj_pL_SYNTHETIC.npy'), M_proj.T)
    res3 = run_audit(os.path.join(d, 'M_proj_pL_SYNTHETIC.npy'),
                     os.path.join(d, 'waves_SYNTHETIC.npy'),
                     os.path.join(out_dir, 'selftest_layout_pL'), layout='pL')
    ck('pL 布局与 Lp 结果一致',
       res3['per'][2]['zero_norm'] == per[2]['zero_norm']
       and res3['summary']['n_nonfinite_total'] == res['summary']['n_nonfinite_total'])

    ok = all(c for _, c in checks)
    for name, c in checks:
        print(('PASS' if c else 'FAIL'), '-', name)
    print('SELFTEST', 'PASSED' if ok else 'FAILED',
          f'({sum(c for _, c in checks)}/{len(checks)})')
    return ok


def main():
    ap = argparse.ArgumentParser(description='P3 物理非负端元审计（仅审计，不投影、不训练）')
    ap.add_argument('--m_projected')
    ap.add_argument('--m_raw', default=None)
    ap.add_argument('--wavelengths')
    ap.add_argument('--layout', choices=['Lp', 'pL'], default='Lp',
                    help='端元矩阵布局：Lp=(波段,端元) 默认；pL=(端元,波段)')
    ap.add_argument('--out_dir', default='./audit_out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        ok = selftest(a.out_dir)
        sys.exit(0 if ok else 1)
    if not a.m_projected or not a.wavelengths:
        ap.error('--m_projected 与 --wavelengths 为必需（或使用 --selftest）')
    res = run_audit(a.m_projected, a.wavelengths, a.out_dir,
                    layout=a.layout, m_raw_path=a.m_raw)
    print(pd_string(res))
    print('DONE ->', a.out_dir)


def pd_string(res):
    import pandas as pd
    return pd.DataFrame(res['per']).drop(
        columns=['anomalous_band_wavelengths_nm', 'raw_fields_null_reason'],
        errors='ignore').to_string()


if __name__ == '__main__':
    main()
