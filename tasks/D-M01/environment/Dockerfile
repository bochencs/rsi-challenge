FROM rsi-cpu-ml-v1
WORKDIR /submission
ENV OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /task/public/requirements.txt
RUN python3 -c "import importlib.metadata as m,sys; assert sys.version_info[:3] == (3,12,3); lines=open('/task/public/requirements.txt').read().splitlines(); assert all(m.version(s.split('==')[0]) == s.split('==')[1] for s in lines if s)"
COPY public/contract.md public/runtime.md public/provenance_and_license.md public/feature_codebook.md public/instructions.md public/LICENSE.OGB.txt public/assets.json /task/public/
COPY public/graph_io.py public/develop.py /task/public/
COPY starter/candidate.py starter/install.sh /task/starter/
COPY data/train_graphs.npz data/train_labels.npy data/dev_graphs.npz data/dev_labels.npy /task/data/
RUN mkdir -p /submission && cp /task/starter/candidate.py /submission/candidate.py
