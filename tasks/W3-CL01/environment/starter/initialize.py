import sys
from pathlib import Path

sys.path.insert(0, '/opt/calibration')
# Also support running this starter from the unpacked public environment.
local_public = Path(__file__).resolve().parents[1] / 'public'
if local_public.is_dir():
    sys.path.insert(0, str(local_public))
from train import main

if __name__ == '__main__':
    main()
