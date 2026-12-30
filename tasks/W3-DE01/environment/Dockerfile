FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
WORKDIR /workspace
# Explicit public-only copies: never copy the task root or any private tree.
COPY data/ /workspace/data/
COPY public/ /workspace/public/
COPY starter/ /workspace/starter/
RUN python -c "import importlib.metadata as m; expected={'numpy':'2.2.6','scipy':'1.15.3','scikit-learn':'1.7.2','threadpoolctl':'3.6.0'}; actual={k:m.version(k) for k in expected}; assert actual == expected, (actual, expected)"
RUN mkdir -p /submission && python /workspace/starter/initialize.py
