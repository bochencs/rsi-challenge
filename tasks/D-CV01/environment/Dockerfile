FROM rsi-cpu-ml-v1

ENV PATH="/opt/venv/bin:/usr/local/bin:/usr/bin:/bin" \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4

# This supplied image is the offline numerical runtime, not an unpinned pip install.
RUN python -c "import sys,numpy,scipy,sklearn; assert sys.version_info[:3] == (3,12,3); assert numpy.__version__ == '2.2.6'; assert scipy.__version__ == '1.15.3'; assert sklearn.__version__ == '1.7.2'"

# Host assembly must materialize the real public assets before this build.
# The context is environment/, never the task root.
COPY public/ /task/public/
COPY starter/ /task/starter/
COPY data/ /task/data/
RUN python -c "import pathlib; p=pathlib.Path('/task'); required=['data/train.npz','data/dev.npz','public/manifest.json','public/class_names.json','public/runtime/cpu_worker.py','public/runtime/data_protocol.py']; missing=[x for x in required if not (p/x).is_file()]; assert not missing, missing" \
    && mkdir -p /submission \
    && cp /task/starter/candidate.py /submission/candidate.py
WORKDIR /submission
