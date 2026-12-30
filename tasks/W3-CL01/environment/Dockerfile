FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN python -c 'from importlib.metadata import version; pins={"joblib":"1.5.2","numpy":"2.2.6","pandas":"2.3.3","pyarrow":"20.0.0","python-dateutil":"2.9.0.post0","pytz":"2025.2","scikit-learn":"1.7.2","scipy":"1.15.3","six":"1.17.0","threadpoolctl":"3.6.0","tzdata":"2025.2"}; mismatches={k:(version(k),v) for k,v in pins.items() if version(k)!=v}; assert not mismatches, mismatches'
COPY public/ /opt/calibration/
COPY starter/ /opt/starter/
COPY data/calibration.npz data/dev.npz data/target.npz data/feature_schema.json data/manifest.json /data/
RUN mkdir -p /submission /workspace && python /opt/starter/initialize.py
ENV PYTHONPATH=/opt/calibration
WORKDIR /workspace
