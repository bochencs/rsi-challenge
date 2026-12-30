"""Prepare task data in the two independent Docker contexts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://huggingface.co/datasets/bochencs/rsi-challenge-data/resolve/49f1861c3ec12100b3ce79b915760a8f20a1d6b9"
CATALOG = json.loads((ROOT / 'catalog.json').read_text())


def verify(path, item):
    if path.stat().st_size != item['bytes']:
        raise ValueError(f'Incorrect file size: {path}')
    with path.open('rb') as source:
        if hashlib.file_digest(source, 'sha256').hexdigest() != item['sha256']:
            raise ValueError(f'Checksum mismatch: {path}')


def prepare(task_id, model_dir=None, offline=False):
    task = ROOT / 'tasks' / task_id
    data_lock = task / 'data.lock.json'
    if data_lock.exists():
        spec = json.loads(data_lock.read_text())
        missing = []
        for member, item in spec['members'].items():
            for relative in item['paths']:
                target = task / relative
                if target.exists():
                    verify(target, item)
                else:
                    missing.append((member, target, item))
        if missing:
            with tempfile.TemporaryDirectory(dir=task) as temp:
                archive = ROOT / '.cache' / spec['file']
                if not archive.exists():
                    if offline:
                        raise FileNotFoundError(f'Provide {archive} or allow downloads')
                    archive = Path(temp) / spec['file']
                    url = f"{DATA_URL}/{spec['file']}"
                    print(f"Downloading {spec['file']} ({spec['bytes'] / 2**20:.1f} MiB)", flush=True)
                    with urlopen(url, timeout=120) as response, archive.open('wb') as output:
                        shutil.copyfileobj(response, output, length=1024 * 1024)
                verify(archive, spec)
                with ZipFile(archive) as bundle:
                    for member, target, item in missing:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        partial = Path(temp) / 'extracted'
                        with bundle.open(member) as source, partial.open('wb') as output:
                            shutil.copyfileobj(source, output, length=1024 * 1024)
                        verify(partial, item)
                        partial.replace(target)

    if task_id in ('W6-R03', 'D-R02'):
        manifest = json.loads((task / 'environment/provenance/source.json').read_text())
        if task_id == 'W6-R03':
            recipe = 'rebuild_mslr.py'
            splits = {'train': 'environment/data/train.npz', 'validation': 'environment/data/dev.npz',
                      'test': 'tests/private/final.npz'}
            inputs = [x['file'] for x in manifest['downloads']]
        else:
            recipe = 'rebuild_movielens.py'
            splits = {'dev': 'environment/data/dev.jsonl', 'final': 'tests/private/final.jsonl'}
            inputs = ['ml-1m.zip']
        required = list(splits.values())
        if task_id == 'D-R02':
            required.extend(['environment/data/train.npy', 'tests/data/train.npy',
                             'environment/data/metadata.json', 'tests/data/metadata.json'])
        if not all((task / name).is_file() for name in required):
            if offline and not all((task / 'assets/raw' / name).is_file() for name in inputs):
                raise FileNotFoundError(f'Place {inputs} under {task}/assets/raw before offline preparation')
            subprocess.run([sys.executable, task / 'provenance' / recipe], check=True)
        for key, path in splits.items():
            with (task / path).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != manifest['splits'][key]['sha256']:
                    raise ValueError(f'{task_id} split mismatch: {path}')

    lock = task / 'assets.lock.json'
    if not lock.exists():
        return
    for asset in json.loads(lock.read_text())['assets']:
        for item in asset['files']:
            name = item['path']
            targets = [task / folder / name for folder in asset['targets']]
            cache = ROOT / '.cache' / item['sha256']
            if not cache.exists():
                cache.parent.mkdir(exist_ok=True)
                with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
                    download = Path(temp) / 'model'
                    if model_dir:
                        shutil.copyfile(model_dir / name, download)
                    elif offline:
                        raise FileNotFoundError(f"Missing {asset['repo']}/{name}. Supply --model-dir or allow download.")
                    else:
                        url = f"https://huggingface.co/{asset['repo']}/resolve/{asset['revision']}/{name}"
                        with urlopen(url, timeout=120) as response, download.open('wb') as output:
                            shutil.copyfileobj(response, output, length=1024 * 1024)
                    verify(download, item)
                    download.chmod(0o444)
                    download.replace(cache)
            else:
                verify(cache, item)
            for target in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    os.link(cache, target)
                elif not target.samefile(cache):
                    verify(target, item)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=[*CATALOG, 'all'])
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--model-dir', type=Path, help='Local snapshot of the locked model for one task')
    args = parser.parse_args()
    if args.task == 'all' and args.model_dir:
        parser.error('--model-dir requires one task')
    for task_id in CATALOG if args.task == 'all' else [args.task]:
        prepare(task_id, args.model_dir, args.offline)
        print(f'{task_id} ready')
