"""Generate a portable Ultralytics dataset YAML from an extracted CVAT YOLO export."""

import argparse
from pathlib import Path

import yaml


def post_process(directory: Path) -> Path:
    source = directory / 'data.yaml'
    config = yaml.safe_load(source.read_text(encoding='utf-8'))
    if not isinstance(config, dict) or not config.get('names'):
        raise ValueError(f'{source}: expected a YOLO class names mapping or list')

    splits = {key: [] for key in ('train', 'val', 'test')}
    aliases = {'training': 'train', 'valid': 'val', 'validation': 'val', 'testing': 'test'}
    for folder in sorted((directory / 'images').iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name.casefold()
        split = aliases.get(name, name)
        if split not in splits:
            raise ValueError(f'Unrecognized CVAT subset: {folder}')
        splits[split].append(folder.relative_to(directory).as_posix())

    output = {}
    for split, folders in splits.items():
        if folders:
            output[split] = folders[0] if len(folders) == 1 else folders
        elif split != 'test':
            raise ValueError(f'Missing {split} image directory in {directory / "images"}')
    # Omitting "path: ." makes Ultralytics resolve paths relative to this YAML.
    for key in ('names', 'kpt_shape', 'flip_idx', 'channels'):
        if key in config:
            output[key] = config[key]
    destination = directory / 'data_ultralytics.yml'
    destination.write_text(yaml.safe_dump(output, sort_keys=False, allow_unicode=True), encoding='utf-8')
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-d', '--dir', required=True, type=Path, help='Extracted CVAT YOLO dataset directory')
    args = parser.parse_args(argv)
    try:
        print(post_process(args.dir))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
