"""Verify the archived inputs and reproduce the manuscript figures and SI tables."""

import argparse
from math import isfinite
from pathlib import Path
import subprocess
import sys

from scripts.run_all import SCRIPTS
from tools.verify_source_data import verify_data


ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path, help='Extracted SourceData directory')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'), help='New directory for generated outputs')
    parser.add_argument('--target', choices=('all', 'figures', 'tables'), default='all')
    parser.add_argument('--only', nargs='+', choices=[Path(name).stem for name in SCRIPTS],
                        help='Figure script stems to run with --target figures')
    parser.add_argument('--dpi', type=float, help='Override the PNG resolution for figures')
    parser.add_argument('--check-only', action='store_true', help='Verify inputs without creating output files')
    args = parser.parse_args()
    if args.only and args.target != 'figures':
        parser.error('--only requires --target figures.')
    if args.dpi is not None and (not isfinite(args.dpi) or args.dpi <= 0 or args.target == 'tables'):
        parser.error('--dpi must be positive and applies to figure generation.')

    data_root = args.data_root.resolve()
    if args.check_only:
        verify_data(data_root)
        return

    output = args.output_dir.resolve()
    if output.is_relative_to(data_root):
        parser.error('Choose an output directory outside SourceData.')
    if output.exists():
        parser.error(f'Choose a fresh output directory. This path already exists: {output}')
    verify_data(data_root)
    output.mkdir(parents=True, exist_ok=False)

    if args.target != 'tables':
        figure_args = ['--data-root', data_root, '--output-dir', output / 'figures']
        if args.only:
            figure_args.extend(['--only', *args.only])
        if args.dpi is not None:
            figure_args.extend(['--dpi', args.dpi])
        run('scripts/run_all.py', *figure_args)
    if args.target != 'figures':
        run('tools/reproduce_si_tables.py', '--data-root', data_root, '--output-dir', output / 'si_tables')


if __name__ == '__main__':
    main()
