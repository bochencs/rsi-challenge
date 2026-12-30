# Offline runtime and API notes

Base: rsi-cpu-ml-v1, Python 3.12.3, CPU-only. The supplied Charliecloud archive has SHA-256 1f794624ede64969e4447a7197e736b11d94ffa88dc30db267872a7febb4149f. This is the SHA-256 of a Charliecloud tar.gz, not an OCI registry digest. Dockerfiles use FROM rsi-cpu-ml-v1. Task build context is environment/ only.

Exact Python dependencies are in requirements.txt: joblib 1.5.2, NumPy 2.2.6, pandas 2.3.3, pyarrow 20.0.0, python-dateutil 2.9.0.post0, pytz 2025.2, scikit-learn 1.7.2, SciPy 1.15.3, six 1.17.0, threadpoolctl 3.6.0, tzdata 2025.2. The image checks installed versions without downloading or installing packages.

No torch, RDKit, OGB Python package, tqdm, GPU, external service, or network access is supplied or required. Standard-library modules and these installed packages are available. No pretrained model is supplied.

The 8 CPUs and 32768 MB are cooperative reservations, not strict cgroup quotas or hardware-exclusive performance claims. Research is one 5400-second agent episode; final verification has its own 1800-second timeout. Build time is separate. All task-specific training and timing feasibility remain unmeasured.

## Interface use

Import graph_io.load_graphs(path) to load the NPZ into read-only graph dictionaries. load_labels(path, expected_count=None, expected_positives=None) loads a read-only int8 vector. No original IDs or molecular mappings are exposed. NumPy permits inspecting array.shape and dtype, and allocating writable derived arrays with copy(); do not mutate supplied data.

fit receives the fitting graphs, aligned labels, and an integer seed. Return your model as an ordinary Python object. predict receives that same model and a graph list and must return a finite NumPy floating vector, including an empty vector for an empty list. It may be called on different query batches; inference must not learn from queries. No serialization is necessary or inherited.

Useful installed APIs include scipy.sparse.csr_matrix and hstack for sparse matrices; sklearn.feature_extraction.FeatureHasher(input_type='dict') for fixed-dimensional hashing; sklearn.preprocessing.StandardScaler for fitted scaling; sklearn.linear_model.LogisticRegression.fit and decision_function/predict_proba; sklearn.ensemble.ExtraTreesClassifier and HistGradientBoostingClassifier; and sklearn.metrics.roc_auc_score for public diagnostics. Fit any learned transforms using permitted fitting data, then reuse their transform methods at inference. scikit-learn estimators accept array-like labels and return NumPy outputs. FeatureHasher does not need a learned vocabulary. Set random_state from the supplied seed for stochastic estimators. threadpoolctl.threadpool_limits can bound numerical-library thread pools cooperatively.

The public development runner is direct local execution of solver-controlled source using public data only. It does not enforce a private-file boundary and is not the final verifier. Source must be self-contained under /submission except for installed dependencies; do not rely on an unexported module, cache, current working directory, or solution/ path.

Python bytecode writes are disabled in the public image and development loader. Final source export ignores interpreter-created __pycache__/*.pyc files; it does not inherit or execute them. Other non-.py model/data artifacts remain prohibited.
