"""Execute the standalone notebook headlessly, with its own shared configuration."""
import argparse
import ast
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['bundled_smoke', 'full'], default='bundled_smoke')
    parser.add_argument('--source', type=Path, help='Saved seed folder; required for full')
    parser.add_argument('--output', type=Path, help='Persistent output folder')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--pilot-only', action='store_true')
    args = parser.parse_args()
    if args.profile == 'full' and args.source is None:
        parser.error('--profile full requires --source /path/to/full/seed_0')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    root = Path(__file__).resolve().parent
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['FROZEN_RECALL_PROFILE'] = args.profile
    os.environ['FROZEN_RECALL_SOURCE'] = str((args.source or root/'recall_assets/smoke_seed_0').resolve())
    os.environ['FROZEN_RECALL_OUTPUT'] = str((args.output or root.parent/'outputs/frozen_memory_recall'/args.profile).resolve())
    notebook = json.loads((root/'frozen_memory_recall.ipynb').read_text(encoding='utf8'))
    namespace = {'__name__': '__main__'}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        tags = cell.get('metadata', {}).get('tags', [])
        # Execute the notebook's actual setup, runtime, config, checks and pilot.
        if not set(tags).intersection({'setup', 'runtime', 'config', 'correctness', 'pilot'}):
            continue
        source = ''.join(cell['source'])
        ast.parse(source)
        exec(compile(source, '<frozen-recall-notebook>', 'exec'), namespace)
        if 'config' in tags:
            namespace['CONFIG'].update(device=args.device, batch_size=args.batch_size)
            if args.source and (args.source.parent/'manifest.json').is_file():
                manifest_path = args.source.parent/'manifest.json'
                manifest = json.loads(manifest_path.read_text(encoding='utf8'))
                protocol = manifest['protocol']
                namespace['CONFIG']['source_description'] = (
                    f"{protocol.get('dataset_key',protocol.get('dataset','unspecified dataset'))} frozen CNN; "
                    f"{protocol['config']['epochs']} epochs; {args.source.name}; run {args.source.parent.name}")
    if not args.pilot_only:
        rows = namespace['recall'].run(namespace['CONFIG'], namespace['OUTPUT_ROOT']/'full')
        print(f'Completed {len(rows)} per-read summary rows.')
    print('Results:', namespace['OUTPUT_ROOT'])


if __name__ == '__main__':
    main()
