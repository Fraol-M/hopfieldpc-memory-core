"""Install a server-exported ZIP for offline local querying."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, nargs='?')
    parser.add_argument('--destination', type=Path, default=ROOT/'bundles')
    parser.add_argument('--export-run', type=Path, help='Optional existing completed server run to package without retraining')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts')
    args = parser.parse_args()
    if args.export_run:
        import json
        from benchmarks.datasets import load_dataset
        from hopfieldpc.bundles import export_bundle
        m = json.loads((args.export_run/'manifest.json').read_text(encoding='utf8'))
        key = m['protocol'].get('dataset_key',m['protocol'].get('dataset','mnist'))
        data = load_dataset(key,args.data_dir,download=False)
        print('Exported:',export_bundle(args.export_run,args.seed,args.output,data=data))
        return
    if args.archive is None: parser.error('Provide a ZIP to import, or --export-run for an existing server run')
    from hopfieldpc.bundles import import_bundle
    print('Installed offline query bundle:', import_bundle(args.archive, args.destination))


if __name__ == '__main__': main()
