# Build with environment/ as the context. The integration owner must load and
# verify the supplied rsi-cpu-ml-v1 archive before building. Its supplied SHA256
# identifies a Charliecloud archive, not an OCI registry digest.
FROM rsi-cpu-ml-v1

ENV OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    BLIS_NUM_THREADS=8 \
    NUMEXPR_NUM_THREADS=8 \
    VECLIB_MAXIMUM_THREADS=8 \
    PYTHONDONTWRITEBYTECODE=1

# Verify the frozen environment; never install packages or download assets.
RUN python3 -c 'import sys; from importlib.metadata import version; expected = {"numpy":"2.2.6", "pandas":"2.3.3", "scipy":"1.15.3", "scikit-learn":"1.7.2", "pyarrow":"20.0.0", "joblib":"1.5.2", "threadpoolctl":"3.6.0", "python-dateutil":"2.9.0.post0", "pytz":"2025.2", "tzdata":"2025.2", "six":"1.17.0"}; assert sys.version_info[:3] == (3, 12, 3), sys.version; actual = {name: version(name) for name in expected}; assert actual == expected, actual'

WORKDIR /app
COPY . /app
RUN mkdir -p /submission /app/data && cp /app/starter/candidate.py /submission/candidate.py

# This context contains public data and runtime only.
