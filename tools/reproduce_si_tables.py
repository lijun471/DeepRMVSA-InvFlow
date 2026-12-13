"""Recreate the numerical SI Tables S2-S13 from the archived result ledgers."""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import t


def reproduce(data_root):
    def read(name):
        return pd.read_csv(data_root / 'analysis_ledgers' / name)

    syn = read('SD42_synthetic_product_metrics.csv')
    tables = {'S2': syn.groupby(['H', 'W', 'qbits'], as_index=False).agg(
        n=('seed', 'size'), GT_SAD=('GT_SAD_deg', 'mean'), GT_SAD_sd=('GT_SAD_deg', 'std'),
        GT_RMSE=('GT_A_RMSE', 'mean'), GT_RMSE_sd=('GT_A_RMSE', 'std'),
        SAD_or=('reference_SAD_deg', 'mean'), SAD_or_sd=('reference_SAD_deg', 'std'),
        RMSE_or=('reference_A_RMSE', 'mean'), RMSE_or_sd=('reference_A_RMSE', 'std'),
        PSNR=('PSNR_db', 'mean'), bpppb=('bpppb', 'mean'))}
    scale = read('SD39_synthetic_scale_metrics.csv')
    scale['peak_RSS_GiB'] = scale.peak_RSS_bytes / 2**30
    tables['S3'] = scale.groupby('N', as_index=False).agg(
        runs=('repeat', 'size'), bytes_median=('nbytes', 'median'), bytes_min=('nbytes', 'min'), bytes_max=('nbytes', 'max'),
        seconds_median=('encode_s', 'median'), seconds_min=('encode_s', 'min'), seconds_max=('encode_s', 'max'),
        peak_RSS_GiB=('peak_RSS_GiB', 'median'), PSNR=('psnr_db', 'median'), SAM=('sam_deg', 'median'))
    l2b = read('SD5_emit_l2b_calibrated_tests.csv')
    tables['S4'] = l2b.loc[l2b.verdict.isin(['PASS', 'FAIL']),
                           ['scene', 'mineral', 'support', 'contrast', 'p_holm_full_precision', 'verdict']]
    native = read('SD1_emit_native_scene_metrics.csv')
    native = native[(native.scale == 'full') & (native.qbits == 8)]
    native_fields = ['valid_pixels', 'bare_ifc_bytes', 'complete_bytes', 'bare_bpppb', 'psnr_db', 'sam_deg', 'ssim']
    tables['S5'] = native[native_fields].agg(['mean', 'std', 'min', 'max']).T.rename_axis('metric').reset_index()

    em = read('SD37_emit_20_scene_development_metrics.csv')
    arms = []
    for arm in ('R3', 'R5'):
        psnr, sam, ssim, rate = (em[f'{arm} optimized {field}'] for field in
                                 ('PSNR (dB)', 'SAM (deg)', 'SSIM', 'rate (bpppb)'))
        arms.append({'arm': arm, 'PSNR': psnr.mean(), 'PSNR_sd': psnr.std(), 'SAM': sam.mean(), 'SAM_sd': sam.std(),
                     'SSIM': ssim.mean(), 'SSIM_sd': ssim.std(), 'bpppb': rate.mean(), 'min': rate.min(), 'max': rate.max()})
    tables['S6'] = pd.DataFrame(arms)

    easy = read('SD14_hyspecnet_easy_rd.csv')
    hard = read('SD15_hyspecnet_hard_rd.csv')
    residual = read('SD17_hyspecnet_residual_rd.csv').rename(columns={'bpppb': 'Rate (bpppb)'})
    operating_points = [
        ('Easy', easy, 'DeepRMVSA-InvFlow', '8-bit'), ('Easy', easy, 'PCA+JPEG2000', 'k5/CR20'),
        ('Easy', easy, '3D-CAE', '1bpppc'), ('Easy', easy, 'DeepRMVSA-InvFlow + residual', 'IFR2 rank-4 4-bit'),
        ('Easy', residual, 'RSZ2 step=1', None), ('Hard', hard, 'DeepRMVSA-InvFlow', '8-bit'),
        ('Hard', hard, 'PCA+JPEG2000', 'k5/CR20'),
    ]
    rows = []
    for split, ledger, method, config in operating_points:
        point = ledger[ledger.Method == method]
        if config is not None:
            point = point[point.Configuration == config]
        if len(point) != 1:
            raise ValueError(f'Expected one operating point for {(split, method, config)}')
        metrics = point[['Rate (bpppb)', 'PSNR (dB)', 'SAM (deg)', 'SSIM']].iloc[0].to_dict()
        rows.append({'split': split, 'method': method, 'configuration': config, **metrics})
    tables['S7'] = pd.DataFrame(rows)

    paired = read('SD38_hyspecnet_paired_budget.csv')
    paired = paired.groupby('target', as_index=False).agg(
        n=('PSNR_gain', 'size'), actual=('actual_bpppb', 'mean'), reference=('baseline_rate', 'mean'),
        PSNR=('psnr_db', 'mean'), SAM=('sam_deg', 'mean'), gain=('PSNR_gain', 'mean'), gain_se=('PSNR_gain', 'sem'))
    half = t.ppf(0.975, paired.n - 1) * paired.gain_se
    tables['S8'] = paired.assign(gain_CI_low=paired.gain-half, gain_CI_high=paired.gain+half).drop(columns='gain_se')

    q4 = read('SD40_hyspecnet_quantization_bbans.csv')
    q8 = read('SD40_hyspecnet_q8_paired_loss.csv')
    losses = [('Fixed 4-bit', q4.old_q16_psnr_db - q4.old_q4_psnr_db),
              ('Adaptive 4-bit', q4.PSNR_loss_vs_q16_db), ('8-bit', q8.PSNR_loss_vs_q16_db)]
    tables['S9'] = pd.DataFrame([{'tier': tier, 'n': len(v), 'mean': v.mean(), 'sd': v.std(),
                                  'max': v.max(), 'over_2_dB': (v > 2).sum()} for tier, v in losses])
    pilot = read('SD51_stage2_nonnegative_paired_deltas.csv')
    pilot['raw_energy_reduction_pct'] = 100 * pilot.relative_reduction_raw_negative_squared_energy
    pilot.loc[pilot.scene == 'EMIT-02', 'raw_energy_reduction_pct'] = None
    tables['S10'] = pilot[['scene', 'role', 'raw_energy_reduction_pct',
                          'delta_projected_mean_library_sad_deg', 'delta_projected_psnr_db']]
    jetson = read('SD32_emit_jetson_multiscene.csv')
    jetson = jetson[(jetson.platform == 'Jetson25W') & (jetson.input_kind == 'real_EMIT')]
    tables['S11'] = jetson.groupby('scene', as_index=False).agg(
        n=('repeat', 'size'), seconds_median=('full_encode_s', 'median'),
        seconds_min=('full_encode_s', 'min'), seconds_max=('full_encode_s', 'max'),
        net_J=('net_energy_J_VDD_IN_minus_idle', 'median'), PSNR=('PSNR_dB', 'mean'),
        SAM=('SAM_deg', 'mean'), bpppb=('bpppb', 'mean'))
    tables['S12'] = read('SD33_emit_pushbroom_board_metrics.csv')[[
        'scene', 'full_encode_seconds', 'line_MLP_mean_ms', 'online_MLP_p95_ms', 'line_update_plus_MLP_mean_ms', 'final_bytes']]
    tables['S13'] = read('SD46_emit_rtx_replay_metrics.csv')[[
        'scene', 'GPU_steady_ms_per_row', 'GPU_actual_standalone_forward_p95_ms', 'paced_first_row_latency_ms',
        'paced_p95_latency_ms', 'paced_last_row_tail_ms', 'paced_steady_batches_within_256ms', 'paced_steady_batches']]
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    tables = reproduce(args.data_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for number, table in tables.items():
        table.to_csv(args.output_dir / f'Table_{number}.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    main()
