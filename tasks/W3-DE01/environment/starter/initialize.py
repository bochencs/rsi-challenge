"""Build the public ridge warm start; never executed merely by importing."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'public'))
from train import main


def initialize():
    # A bounded, honest public-data fit: at most 2,000 rows from each of six
    # corpus/fit domain groups; smaller groups contribute all their rows.
    # This is not a claim that a full-data ridge fit meets the build budget.
    main(['ridge', '--data', '/workspace/data',
          '--output', '/submission/student.npz', '--seed', '17',
          '--pca-rows-per-group', '2000', '--ridge-alpha', '1.0',
          '--ridge-iterations', '200'])


if __name__ == '__main__':
    initialize()
