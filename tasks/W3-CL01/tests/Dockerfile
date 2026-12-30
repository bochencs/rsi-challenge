FROM rsi-cpu-ml-v1

# Build context is tests/, not the task root. build_assets stages only the
# independently implemented public runtime into tests/public/.
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/verifier
COPY public/develop.py /opt/public/develop.py
COPY scorer.py final.py test.sh /opt/verifier/
COPY private/final.npz private/manifest.json /opt/verifier/private/
RUN chmod 0555 /opt/verifier/test.sh && chmod -R a-w /opt/public /opt/verifier
CMD ["/bin/sh", "/opt/verifier/test.sh"]
RUN mkdir -p /tests && ln -s /opt/verifier/test.sh /tests/test.sh
