"""Trusted final entry point. Never import anything from /submission (R2).

Assembly must copy environment/develop.py unchanged to /tests/develop.py,
copy the caller's trusted training.py unchanged to /tests/training.py, and
install pristine frozen modules/assets. The final seed and original deadline
are required controller inputs. This emits a numerical result, not Harbor's
reward channel; the supplied Harbor adapter is still required.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from develop import main

if __name__ == '__main__':
    raise SystemExit(main(mode='final'))
