"""Check the SourceData version required by these figure and table scripts."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / 'docs' / 'SOURCE_DATA_SHA256SUMS.txt'


def verify_data(root):
    root = root.resolve()
    if not root.is_dir():
        raise SystemExit(f'SourceData directory was not found: {root}')
    records = MANIFEST.read_text(encoding='utf-8').splitlines()
    if not records:
        raise SystemExit('The SourceData manifest is empty.')
    for record in records:
        expected, name = record.split('  ', 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise SystemExit(f'Missing or invalid SourceData file: {name}')
        with path.open('rb') as stream:
            actual = file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise SystemExit(f'SourceData checksum mismatch: {name}')
    print(f'Verified {len(records)} SourceData files.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path)
    verify_data(parser.parse_args().data_root)


if __name__ == '__main__':
    main()
