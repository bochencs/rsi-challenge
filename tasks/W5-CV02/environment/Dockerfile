FROM rsi-cpu-ml-v1

USER root
WORKDIR /task
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

# The host must supply the qualified canonical image under this name.
# No network installation or backbone extraction occurs in the agent image.
RUN /opt/venv/bin/python -c "import sys, numpy, scipy, sklearn; assert sys.version_info[:3] == (3,12,3); assert numpy.__version__ == '2.2.6'; assert scipy.__version__ == '1.15.3'; assert sklearn.__version__ == '1.7.2'"

# These are the only task inputs admitted to this image. In particular there
# is no COPY of the task root, tests, authoring, or the reference solution.
COPY public/ /task/public/
COPY starter/ /task/starter/
COPY data/base.npz /task/data/base.npz
COPY data/dev.npz /task/data/dev.npz
RUN mkdir -p /submission && chmod -R a+rX /task
