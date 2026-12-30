import importlib.metadata
from pathlib import Path


def main():
    lock = Path('/task/requirements.lock')
    for line in lock.read_text().splitlines():
        if line.strip():
            name, version = line.strip().split('==')
            actual = importlib.metadata.version(name)
            if actual != version:
                raise RuntimeError(f'{name}: expected {version}, found {actual}')


if __name__ == '__main__':
    main()
