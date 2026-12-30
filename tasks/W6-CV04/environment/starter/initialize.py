"""Export the genuine unchanged pretrained baseline as a full-key checkpoint."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'public'))
from train import export_model, load_base, seed_all, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default='/task/model')
    parser.add_argument('--output', default='/submission/model.safetensors')
    args = parser.parse_args()
    seed_all()
    _, model = load_base(args.model_dir)
    export_model(model, args.output)
    print('Unchanged pretrained checkpoint:', args.output)
    print('SHA-256:', sha256_file(args.output))


if __name__ == '__main__':
    main()
