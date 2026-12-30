FROM rsi-cpu-ml-v1
WORKDIR /tests
ENV OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONHASHSEED=0
COPY runtime/cpu_worker.py /tests/runtime/cpu_worker.py
COPY core.py worker.py verify.py controls.py develop.py test.sh /tests/
COPY private/fit_graphs.npz private/fit_labels.npy private/test_graphs.npz private/test_labels.npy /tests/private/
RUN python3 -c "import hashlib,sys,numpy,sklearn; assert sys.version_info[:3] == (3,12,3); assert numpy.__version__ == '2.2.6'; assert sklearn.__version__ == '1.7.2'; assert hashlib.sha256(open('/tests/runtime/cpu_worker.py','rb').read()).hexdigest() == '4f12fdeb57e4bdea0e08892fff0435b969cd87ee6cd835fd83b2073acee608ed'" && chmod 700 /tests/private && chmod 600 /tests/private/* && chmod 755 /tests/test.sh
