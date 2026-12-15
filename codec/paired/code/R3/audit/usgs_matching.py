#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
usgs_matching.py
================
P3：命名谱库匹配（USGS splib 风格），改良自
demo/code/experiments/F3_L2B/demo_USGS_endmember_mapping.py。

相对旧脚本的修正
----------------
1. 输入形状显式：--layout {Lp,pL}，默认 Lp = (L 波段, p 端元)；旧脚本隐含
   (p, C) 且无校验。
2. top-k 全部输出真实库名称与 SAD；旧脚本把 top1 之外的名称也改写成
   "no confident match"，丢失消歧信息。本脚本仅对 best 做阈值判定，
   并额外给出 best 与 second 的 margin（度）。
3. 库谱三次样条严格限定在原库波长范围内（范围外 = NaN，不外推）；逐条记录
   共同覆盖波段数 / 覆盖率 / 共同波长范围；覆盖率不足（默认 <0.8 或共同波段
   <20）**不得参与匹配**，并在诊断表中记录排除原因。旧脚本只悄悄 skip。
4. 阈值默认 15°，明确标注为"预注册的描述性阈值"，不是物理/ GT 判定；
   库匹配整体只是描述性证据，非负也不等于物理有效。
5. 图分两张：原始幅值图（端元保持解码原始幅值，库谱用右侧独立纵轴，绝不
   把归一化形状冒充原始辐射）+ 单独的形状归一化匹配图（标题明确注明
   "normalized for shape comparison only"）。
6. manifest 记录：全部库文件 SHA256、库版本说明（--lib_version）、本脚本
   代码 hash、输入（端元/波长）hash、全部参数。

输入
----
  --endmembers PATH   .npy 端元矩阵（默认 L×p）
  --wavelengths PATH  .npy (L,) 波长 nm
  --splib PATH        库目录（*.txt 两列：波长nm 反射率；或 CSV 首列波长，
                      其余每列一条谱，首行表头）或单个文件
  --layout {Lp,pL}    默认 Lp
  --topk INT          默认 3
  --sad_threshold_deg FLOAT  默认 15.0（描述性阈值）
  --min_coverage FLOAT       默认 0.8（共同覆盖波段占比下限）
  --min_common_bands INT     默认 20（共同覆盖波段数下限）
  --lib_version STR   库版本说明，记入 manifest（如 'USGS splib07a'）
  --out_dir DIR
  --selftest          synthetic software-only 自测
输出（--out_dir）
  usgs_matches.csv               每端元 top-k 真实名称 + SAD + margin + 判定
  usgs_matching_diagnostics.csv  每端元×每条库谱：SAD/覆盖/排除原因
  usgs_raw_amplitude.png/.pdf    原始幅值图（双纵轴，不归一化）
  usgs_shape_normalized.png/.pdf 形状归一化匹配图（明确标注非原始幅值）
  usgs_matching_manifest.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np


def _makedirs_retry(path, tries=5, wait=0.4):
    for _ in range(tries):
        try:
            os.makedirs(path, exist_ok=True)
            return
        except OSError:
            time.sleep(wait)
    os.makedirs(path, exist_ok=True)


def _savefig_retry(fig, out_path, tries=5, wait=0.4, **kw):
    """共享/挂载文件系统上偶发 ENOENT，重试若干次。"""
    for t in range(tries):
        try:
            fig.savefig(out_path, **kw)
            return
        except (FileNotFoundError, OSError):
            _makedirs_retry(os.path.dirname(out_path))
            time.sleep(wait)
    fig.savefig(out_path, **kw)

RED = (164/255, 105/255, 95/255)
BLUE = (63/255, 110/255, 143/255)
INK = (20/255, 20/255, 20/255)
NO_MATCH = 'no confident match'
DESCRIPTIVE_NOTE = ('SAD 阈值（默认 15°）为预注册的描述性阈值，仅用于标注，'
                    '不构成物理判定；库匹配是描述性证据，不是 ground truth。')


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


def sad_deg(u, v):
    c = float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def orient(M, layout):
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError(f'端元矩阵必须是二维，得到 shape={M.shape}')
    return M if layout == 'Lp' else M.T


def load_splib(path):
    """返回 (entries, file_hashes)。entries: list of dict(name, waves, refl, file)。"""
    files = ([os.path.join(path, f) for f in sorted(os.listdir(path))
              if f.lower().endswith(('.txt', '.csv'))]
             if os.path.isdir(path) else [path])
    entries, hashes = [], {}
    for fp in files:
        hashes[os.path.basename(fp)] = sha256_of(fp)
        try:
            if fp.lower().endswith('.csv'):
                arr = np.loadtxt(fp, skiprows=1, delimiter=',', ndmin=2)
            else:
                arr = np.loadtxt(fp, comments='#', ndmin=2)
        except Exception:
            continue
        if arr.shape[1] == 2:
            entries.append(dict(name=os.path.basename(fp), file=os.path.basename(fp),
                                waves=arr[:, 0], refl=arr[:, 1]))
        elif arr.shape[1] > 2:
            for j in range(1, arr.shape[1]):
                entries.append(dict(name=f'{os.path.basename(fp)}#col{j}',
                                    file=os.path.basename(fp),
                                    waves=arr[:, 0], refl=arr[:, j]))
    return entries, hashes


def resample_within_range(w_src, y, w_dst):
    """三次样条，仅原库波长范围内有效；范围外 NaN（绝不外推）。"""
    from scipy.interpolate import interp1d
    ok = np.isfinite(w_src) & np.isfinite(y) & (y >= 0)
    if ok.sum() < 4:
        return np.full_like(w_dst, np.nan, dtype=float)
    f = interp1d(w_src[ok], y[ok], kind='cubic', bounds_error=False,
                 fill_value=np.nan)
    out = np.asarray(f(w_dst), dtype=float)
    out[(w_dst < w_src[ok].min()) | (w_dst > w_src[ok].max())] = np.nan
    return out


def match_one(e_vec, waves, entries, topk, min_coverage, min_common_bands):
    """返回 (topk list of dict, diagnostics list of dict)。"""
    e_finite = np.isfinite(e_vec)
    n_e = int(e_finite.sum())
    diag, cand = [], []
    for ent in entries:
        yr = resample_within_range(ent['waves'], ent['refl'], waves)
        common = e_finite & np.isfinite(yr)
        n_common = int(common.sum())
        cov = n_common / max(n_e, 1)
        d = dict(library=ent['name'], file=ent['file'], n_common_bands=n_common,
                 coverage_ratio=round(cov, 4),
                 common_wl_min_nm=round(float(waves[common].min()), 2) if n_common else None,
                 common_wl_max_nm=round(float(waves[common].max()), 2) if n_common else None,
                 sad_deg=None, excluded_reason=None)
        if n_common < min_common_bands or cov < min_coverage:
            d['excluded_reason'] = (f'insufficient coverage: {n_common} bands '
                                    f'({cov:.2f} < {min_coverage} 或 < {min_common_bands} 波段)')
            diag.append(d)
            continue
        s = sad_deg(e_vec[common], yr[common])
        d['sad_deg'] = round(s, 4)
        diag.append(d)
        cand.append(dict(name=ent['name'], sad_deg=s, n_common_bands=n_common,
                         coverage_ratio=cov,
                         wl_range=[d['common_wl_min_nm'], d['common_wl_max_nm']],
                         resampled=yr))
    cand.sort(key=lambda c: c['sad_deg'])
    return cand[:topk], diag


def _setup_fig(n_panels, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': INK,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK})
    ncol = 4
    nrow = int(np.ceil(n_panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.6 * nrow),
                             squeeze=False)
    fig.suptitle(title, fontsize=12)
    return plt, fig, axes, nrow, ncol


def make_raw_fig(E, waves, results, out_png, out_pdf):
    """原始幅值图：端元保持解码原始幅值（左轴），库谱反射率独立右轴。"""
    plt, fig, axes, nrow, ncol = _setup_fig(
        E.shape[1], 'Decoded endmembers (RAW amplitude) vs best USGS library match '
        '(library on independent right axis, NOT rescaled to endmember)')
    for i in range(E.shape[1]):
        ax = axes[i // ncol][i % ncol]
        ax.plot(waves, E[:, i], color=RED, lw=1.6, label='decoded (raw amplitude)')
        ax.set_ylabel('decoded amplitude (original units)', fontsize=7, color=RED)
        best = next((c for c in results[i]['topk'] if c['name'] != NO_MATCH), None)
        if best is not None:
            ax2 = ax.twinx()
            ax2.plot(waves, best['resampled'], color=BLUE, lw=1.1, ls='--',
                     label='library (own reflectance units)')
            ax2.set_ylabel('library reflectance', fontsize=7, color=BLUE)
            ax2.tick_params(labelsize=6)
        ax.set_title(f"EM{i+1} — {results[i]['best_name']} "
                     f"({results[i]['best_sad_deg']:.1f}°)" if best is not None
                     else f'EM{i+1} — {NO_MATCH}', fontsize=8)
        ax.spines[['top']].set_visible(False)
        ax.grid(axis='y', color=(0.88, 0.87, 0.85), lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
    for i in range(E.shape[1], nrow * ncol):
        axes[i // ncol][i % ncol].axis('off')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _savefig_retry(fig, out_png, dpi=200)
    _savefig_retry(fig, out_pdf)
    plt.close(fig)


def make_shape_fig(E, waves, results, out_png, out_pdf):
    """形状归一化匹配图：仅供形状比较，标题明确标注非原始幅值。"""
    plt, fig, axes, nrow, ncol = _setup_fig(
        E.shape[1], 'Shape-NORMALIZED comparison only — NOT physical amplitude / radiance')
    for i in range(E.shape[1]):
        ax = axes[i // ncol][i % ncol]
        e = E[:, i]
        ax.plot(waves, e / (np.nanmax(np.abs(e)) + 1e-12), color=RED, lw=1.6,
                label='decoded (max-normalized)')
        best = next((c for c in results[i]['topk'] if c['name'] != NO_MATCH), None)
        if best is not None:
            b = best['resampled']
            ax.plot(waves, b / (np.nanmax(np.abs(b)) + 1e-12), color=BLUE, lw=1.1,
                    ls='--', label='library (max-normalized)')
        ax.set_title(f"EM{i+1} — {results[i]['best_name']} "
                     f"(SAD {results[i]['best_sad_deg']:.1f}°)" if best is not None
                     else f'EM{i+1} — {NO_MATCH}', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color=(0.88, 0.87, 0.85), lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
    for i in range(E.shape[1], nrow * ncol):
        axes[i // ncol][i % ncol].axis('off')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _savefig_retry(fig, out_png, dpi=200)
    _savefig_retry(fig, out_pdf)
    plt.close(fig)


def run_matching(endmembers_path, wavelengths_path, splib_path, out_dir,
                 layout='Lp', topk=3, sad_threshold_deg=15.0,
                 min_coverage=0.8, min_common_bands=20,
                 lib_version='unspecified'):
    import pandas as pd
    _makedirs_retry(out_dir)
    E = orient(np.load(endmembers_path), layout)
    waves = np.asarray(np.load(wavelengths_path), dtype=float).ravel()
    if waves.shape[0] != E.shape[0]:
        raise ValueError(f'波长数 ({waves.shape[0]}) 与矩阵波段维 ({E.shape[0]}) 不一致；'
                         f'若矩阵是 (p, L) 请用 --layout pL')
    entries, file_hashes = load_splib(splib_path)
    if not entries:
        raise RuntimeError('未加载到任何库谱')

    results, diag_rows = [], []
    for i in range(E.shape[1]):
        top, diag = match_one(E[:, i], waves, entries, topk,
                              min_coverage, min_common_bands)
        for d in diag:
            d['endmember'] = i + 1
        diag_rows.extend(diag)
        best = top[0] if top else None
        second = top[1] if len(top) > 1 else None
        within = bool(best and best['sad_deg'] <= sad_threshold_deg)
        rec = dict(
            endmember=i + 1,
            best_name=best['name'] if within else NO_MATCH,
            best_name_raw=best['name'] if best else None,
            best_sad_deg=round(best['sad_deg'], 4) if best else None,
            within_descriptive_threshold=within,
            threshold_deg=sad_threshold_deg,
            margin_deg=(round(second['sad_deg'] - best['sad_deg'], 4)
                        if best and second else None),
            best_n_common_bands=best['n_common_bands'] if best else None,
            best_coverage_ratio=round(best['coverage_ratio'], 4) if best else None,
            best_wl_range_nm=(best['wl_range'] if best else None),
            note=('库覆盖不足，无任何谱参与匹配' if not best else
                  ('' if within else f'best SAD > {sad_threshold_deg}°（描述性阈值）')),
            topk=top,
        )
        for k in range(topk):
            c = top[k] if k < len(top) else None
            rec[f'top{k+1}_name'] = c['name'] if c else None   # 真实名称，不改写
            rec[f'top{k+1}_sad_deg'] = round(c['sad_deg'], 4) if c else None
        results.append(rec)

    # ---- matches CSV（topk 内部对象扁平化）----
    flat = []
    for r in results:
        row = {k: v for k, v in r.items() if k != 'topk'}
        flat.append(row)
    m_csv = os.path.join(out_dir, 'usgs_matches.csv')
    pd.DataFrame(flat).to_csv(m_csv, index=False)
    d_csv = os.path.join(out_dir, 'usgs_matching_diagnostics.csv')
    pd.DataFrame(diag_rows).to_csv(d_csv, index=False)

    make_raw_fig(E, waves, results,
                 os.path.join(out_dir, 'usgs_raw_amplitude.png'),
                 os.path.join(out_dir, 'usgs_raw_amplitude.pdf'))
    make_shape_fig(E, waves, results,
                   os.path.join(out_dir, 'usgs_shape_normalized.png'),
                   os.path.join(out_dir, 'usgs_shape_normalized.pdf'))

    manifest = dict(
        tool='usgs_matching.py (P3, improved from demo_USGS_endmember_mapping.py)',
        disclaimer=[DESCRIPTIVE_NOTE,
                    '非负不等于物理有效；本工具只报告，不强制命名，绝不虚构矿物名。',
                    '库谱三次样条严格限定在原库波长范围内（范围外不外推）。',
                    '原始幅值图与形状归一化图分开输出，归一化图不代表原始辐射。'],
        inputs=dict(endmembers={'path': os.path.abspath(endmembers_path),
                                'sha256': sha256_of(endmembers_path)},
                    wavelengths={'path': os.path.abspath(wavelengths_path),
                                 'sha256': sha256_of(wavelengths_path)},
                    splib_path=os.path.abspath(splib_path),
                    layout_declared=layout),
        library=dict(version_note=lib_version, n_spectra=len(entries),
                     file_sha256=file_hashes),
        code_sha256=code_hash(),
        params=dict(topk=topk, sad_threshold_deg=sad_threshold_deg,
                    min_coverage=min_coverage, min_common_bands=min_common_bands),
        results=[{k: v for k, v in r.items() if k != 'topk'} for r in results],
    )
    man_path = os.path.join(out_dir, 'usgs_matching_manifest.json')
    with open(man_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    return {'matches_csv': m_csv, 'diag_csv': d_csv, 'manifest': man_path,
            'results': results, 'diag': diag_rows}


# ---------------------------------------------------------------- selftest
def selftest(out_dir):
    """synthetic software-only：top-k、margin、覆盖不足排除、no confident match、
    pL 布局一致性。"""
    rng = np.random.default_rng(0)
    L = 200
    waves = np.linspace(400, 2500, L)
    d = os.path.join(out_dir, 'selftest_inputs')
    libdir = os.path.join(d, 'toylib')
    os.makedirs(libdir, exist_ok=True)
    base = np.exp(-((waves - 2200) / 150) ** 2) + 0.3
    names = ['toy_alunite', 'toy_kaolinite', 'toy_calcite']
    lib_specs = []
    for k, nm in enumerate(names):
        sp = base * (1 + 0.2 * np.sin(waves / (80 + 30 * k)))
        lib_specs.append(sp)
        np.savetxt(os.path.join(libdir, f'{nm}.txt'), np.stack([waves, sp], 1))
    # 窄波段库谱（900–1000 nm）→ 覆盖率不足，必须被排除
    narrow_w = np.linspace(900, 1000, 25)
    np.savetxt(os.path.join(libdir, 'toy_narrowband.txt'),
               np.stack([narrow_w, 0.5 + 0.1 * np.sin(narrow_w / 30)], 1))

    p = 4
    E = np.stack([lib_specs[k] + rng.normal(0, 0.005, L) for k in range(3)]
                 + [rng.uniform(0, 1, L)], axis=1)  # 第4条：随机谱 → no confident match
    np.save(os.path.join(d, 'E_SYNTHETIC.npy'), E)
    np.save(os.path.join(d, 'E_pL_SYNTHETIC.npy'), E.T)
    np.save(os.path.join(d, 'waves_SYNTHETIC.npy'), waves)

    res = run_matching(os.path.join(d, 'E_SYNTHETIC.npy'),
                       os.path.join(d, 'waves_SYNTHETIC.npy'),
                       libdir, os.path.join(out_dir, 'selftest_match'),
                       lib_version='synthetic toylib v0 (software-only selftest)')
    r = res['results']
    checks = []
    def ck(name, cond):
        checks.append((name, bool(cond)))

    ck('EM1-3 命中正确名称',
       all(r[i]['best_name'] == names[i] + '.txt' for i in range(3)))
    ck('top-k 保留真实名称（不改写）',
       all(r[0][f'top{k+1}_name'] not in (None, NO_MATCH) for k in range(3)))
    ck('margin = second - best > 0', r[0]['margin_deg'] and r[0]['margin_deg'] > 0)
    ck('best 在描述性阈值内',
       all(r[i]['within_descriptive_threshold'] for i in range(3)))
    ck('EM4 随机谱 → no confident match', r[3]['best_name'] == NO_MATCH)
    ck('EM4 仍保留 top1 真实名称备查', r[3]['best_name_raw'] is not None)
    narrow_excluded = any(d['library'] == 'toy_narrowband.txt'
                          and d['excluded_reason'] for d in res['diag'])
    ck('窄波段库谱因覆盖不足被排除且记录原因', narrow_excluded)
    no_narrow_match = all(c['name'] != 'toy_narrowband.txt'
                          for rec in res['results'] for c in rec['topk'])
    ck('覆盖不足者不出现在任何 top-k', no_narrow_match)
    ck('记录共同覆盖波段数与波长范围',
       r[0]['best_n_common_bands'] >= 20 and r[0]['best_wl_range_nm'][0] == 400.0)

    # manifest 含全部库文件 hash 与代码 hash
    man = json.load(open(res['manifest'], encoding='utf-8'))
    ck('manifest 记录 4 个库文件 SHA256', len(man['library']['file_sha256']) == 4)
    ck('manifest 记录代码 hash 与输入 hash',
       bool(man['code_sha256']) and bool(man['inputs']['endmembers']['sha256']))
    ck('manifest 记录库版本说明',
       man['library']['version_note'].startswith('synthetic toylib'))

    # pL 布局一致性
    res2 = run_matching(os.path.join(d, 'E_pL_SYNTHETIC.npy'),
                        os.path.join(d, 'waves_SYNTHETIC.npy'),
                        libdir, os.path.join(out_dir, 'selftest_match_pL'),
                        layout='pL')
    ck('pL 布局结果与 Lp 一致',
       [x['best_name'] for x in res2['results']] == [x['best_name'] for x in r])

    # 图文件存在且分成两张
    import time as _t
    for fn in ('usgs_raw_amplitude.png', 'usgs_shape_normalized.png'):
        fp = os.path.join(out_dir, 'selftest_match', fn)
        size = -1
        for _ in range(5):  # 挂载 FS 偶发延迟可见性
            try:
                size = os.path.getsize(fp)
                break
            except OSError:
                _t.sleep(0.4)
        ck(f'图 {fn} 已生成', size > 1000)

    ok = all(c for _, c in checks)
    for name, c in checks:
        print(('PASS' if c else 'FAIL'), '-', name)
    print('SELFTEST', 'PASSED' if ok else 'FAILED',
          f'({sum(c for _, c in checks)}/{len(checks)})')
    return ok


def main():
    ap = argparse.ArgumentParser(description='P3 命名谱库匹配（描述性证据，非 GT）')
    ap.add_argument('--endmembers')
    ap.add_argument('--wavelengths')
    ap.add_argument('--splib')
    ap.add_argument('--layout', choices=['Lp', 'pL'], default='Lp',
                    help='端元矩阵布局：Lp=(波段,端元) 默认；pL=(端元,波段)')
    ap.add_argument('--topk', type=int, default=3)
    ap.add_argument('--sad_threshold_deg', type=float, default=15.0,
                    help='预注册的描述性阈值（默认 15°），仅用于标注')
    ap.add_argument('--min_coverage', type=float, default=0.8)
    ap.add_argument('--min_common_bands', type=int, default=20)
    ap.add_argument('--lib_version', default='unspecified',
                    help='库版本说明，如 "USGS splib07a"，记入 manifest')
    ap.add_argument('--out_dir', default='./usgs_out')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()

    if a.selftest:
        ok = selftest(a.out_dir)
        sys.exit(0 if ok else 1)
    if not a.endmembers or not a.wavelengths or not a.splib:
        ap.error('--endmembers/--wavelengths/--splib 为必需（或使用 --selftest）')
    res = run_matching(a.endmembers, a.wavelengths, a.splib, a.out_dir,
                       layout=a.layout, topk=a.topk,
                       sad_threshold_deg=a.sad_threshold_deg,
                       min_coverage=a.min_coverage,
                       min_common_bands=a.min_common_bands,
                       lib_version=a.lib_version)
    import pandas as pd
    print(pd.DataFrame([{k: v for k, v in r.items() if k != 'topk'}
                        for r in res['results']]).to_string())
    print('DONE ->', a.out_dir)


if __name__ == '__main__':
    main()
