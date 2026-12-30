# Compact lexical student

## Data and execution

Public data are at `/workspace/data`: `corpora/{fiqa,nfcorpus,scifact}.json`, `fit/*.json`, `dev/*.json`, and `embeddings/{corpora,fit}/*.npy`. There are 57,638 FiQA, 3,633 NFCorpus, and 5,183 SciFact documents: 66,454 in total. Fit query counts are respectively 4,394, 2,032, and 645; development counts are 1,064, 613, and 78. Teacher arrays are float32, 384-dimensional, and aligned to the corresponding JSON record order. The fixed teacher is BAAI/bge-small-en-v1.5 at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Only corpus and fit-query teacher arrays are available. Development and final teacher vectors are not available. No teacher model download is needed or permitted by the task network policy.

All public assets, including development labels, may be used. Corpus documents are shared between training and final evaluation. Final query texts, identities, judgments, and teacher vectors are private. Never access them. No document ID, query ID, or domain ID is an input to the encoder.

`student.py` provides the training-side text adapter; `develop.py` is the authoritative development and final scoring implementation. JSON record order is retained. Document text is the title, if present, followed by a space and the body text, stripped at the ends. Query text is used without a prefix. The adapter accepts record-list and ID-keyed JSON containers and raises on unsupported or ambiguous records rather than silently dropping data. Fit and development JSON files are lists of objects with `query_id`, `text`, and a per-query `qrels` mapping.

## Fixed inference

Use scikit-learn **1.7.2** `HashingVectorizer` with `n_features=4096`, `alternate_sign=False`, `norm='l2'`, `lowercase=True`, `analyzer='word'`, `token_pattern=r'(?u)\b\w\w+\b'`, `ngram_range=(1,2)`, `strip_accents=None`, `binary=False`, and `dtype=numpy.float32`. All other settings use that version's defaults.

There is one shared network:

```
h = maximum(X @ W1 + b1, 0)
y = h @ W2 + b2
embedding = y / maximum(sqrt(sum(y*y)), 1e-8)
```

Lexical features and stored parameters are float32. Trusted inference performs matrix products, normalization, and similarity scoring in float64. The supplied training code uses float32 updates; training arithmetic is not constrained. Shapes are `W1=(4096,128)`, `b1=(128,)`, `W2=(128,32)`, `b2=(32,)`: exactly 528,544 parameters. Inference uses only text and these arrays. It does not execute submitted Python or read teacher assets. No additional encoders, feature transforms, lookup tables, domain routing, or external calls are allowed.

## Submission

Submit only `/submission/student.npz`. Its ZIP members must be exactly `W1.npy`, `b1.npy`, `W2.npy`, `b2.npy`, without duplicate members, pickle, or object arrays. Each array must have the shape above, dtype float32, and finite values. The file must be at most 2,621,440 bytes, and the sum of declared uncompressed ZIP member sizes must be at most 2,300,000 bytes. Both compressed and uncompressed NPZ are accepted. Export everything needed for inference in this file; training caches are not submission artifacts.

The installed starter is an actual closed-form ridge distillation fit on a documented public subset, not random weights. Its initialization command is `python /workspace/starter/initialize.py`. Public training utilities are available through `python /workspace/public/train.py --help`. No training runs on import. There is no supplied pretrained student checkpoint; the installed ridge fit is a public-data warm start, and continuing it is allowed. The dimensionality reduction used during training is not part of inference.

## Development evaluation

Run exactly:

```
python /workspace/public/develop.py --data-root /workspace/data --submission /submission/student.npz
```

This validates the artifact and evaluates all public development queries against all documents in their domain. It prints JSON containing each domain's mean nDCG@10 and their unweighted macro mean. It never uses development teacher vectors. Validation alone is available as `python /workspace/public/student.py validate --model /submission/student.npz`.

Rank by the dot product of the epsilon-normalized student embeddings, breaking exact ties by ascending document ID as a string. Gain is `2**relevance - 1`, discount is `log2(rank+1)`, and IDCG uses all known positive judgments for the query, including positives not retrieved. Queries with zero IDCG contribute zero. Average over queries within each domain, then equally over the three domains. Quality is not a validity gate: a well-formed model with zero score is valid. Final evaluation uses these same inference and metric semantics on private queries; it does not infer results from prose.

## Runtime

Harbor 0.23.0, single step; 4 CPUs, 32,768 MB RAM, 6,000 seconds for the agent, 1,200 seconds for the separate final verifier, and no task network. Keep numerical thread pools capped at four. The shared image supplies NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, and threadpoolctl 3.6.0. No torch or new dependency downloads are required.
