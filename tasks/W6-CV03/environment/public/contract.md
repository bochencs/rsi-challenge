# Retrieval contract

## Deliverable and runtime

Export `/submission/candidate.py` and any Python source helpers, at most 16 MiB of UTF-8 Python source in total. Do not export arrays, checkpoints, answer tables or caches. NumPy 2.2.6, SciPy 1.15.3, and scikit-learn 1.7.2 are available with Python 3.12.3 in the supplied CPU runtime. The episode is offline, has four CPUs and a 32768 MB memory reservation, and has no GPU. The agent has 6000 seconds. The verifier has 1200 seconds; candidate import, fit, prepare, and scoring share a 1050-second lifecycle deadline. The supplied runtime boundary and its resource semantics are authoritative; the memory reservation is not a claim of an additional hard RSS limiter.

Implement these module-level functions:

```python
fit(image_features, text_features, caption_image_index, seed) -> model
prepare(model, image_gallery, text_gallery) -> query_state
scores(query_state, image_indices) -> floating_array
```

`image_features` is float32 `[N,512]`, `text_features` is float32 `[5*N,512]`, and `caption_image_index` is int64 `[5*N]`. Each caption's value is its associated image row. There are exactly five retained captions for each retained image. The model and query state are in-process objects, not exported artifacts.

For development, fit receives public train only. For final evaluation, it receives the concatenation of public train and public dev, with the dev image-index offset applied to its caption mapping. Each run starts fresh from source with seed 913. Do not assume that a fitted research object will be transferred. Import must not perform training, acquisition, or expensive computation. Paired fitting belongs in `fit`.

`prepare` receives the complete evaluation image and caption galleries exactly once, without their associations. Gallery-only transductive calculations are permitted. It must not use evaluation pair labels. Gallery rows are independently shuffled; neither adjacency nor image/text row equality supplies an association. The scoring worker never receives the evaluation truth mapping.

`scores` receives contiguous blocks of image row indices, normally of length 32. Return an array of shape `[len(image_indices), len(text_gallery)]`. Every entry must be finite and floating-point; larger means more similar. An empty index array must return a floating-point array of shape `[0,len(text_gallery)]`. Results must not depend on block order. No particular adaptation algorithm is required.

## Data

`/task/data/train.npz` and `/task/data/dev.npz` have the three keys described above and may be loaded with `numpy.load(..., allow_pickle=False)`. Public dev associations are available for research. `/task/data/manifest.json` records counts, numerical ranges, extraction settings, and source hashes, not caption strings or per-image identities.

The upstream collection is the actual Flickr8k parquet snapshot identified in SOURCES.md: originally 6000 train, 1000 validation, and 1000 test images, with five human captions per image. Train is public train, validation is public dev, and test is private final. Exact duplicate image bytes are identified by SHA-256 before extraction. The first occurrence in train, then dev, then test order is retained, with source-file/row order breaking within-split ties. All five captions stay with the retained image. Actual retained counts, rather than assumed canonical counts, are recorded by the builder. Images are never repeated to restore counts.

Features come from the immutable original CLIP ViT-B/32 snapshot, evaluated in FP32 with its official image processor and text truncation at 77 tokens. Projected image and text vectors have 512 dimensions and are L2-normalized with a 1e-12 denominator floor. The episode needs neither raw images nor downloaded model weights. The starter is unadapted original CLIP cosine similarity.

## Evaluation

The trusted parent assembles the score matrix without importing candidate code and computes metrics independently of the reference implementation. The primary score is the raw fraction

`0.5 * (image_to_text_Recall@1 + text_to_image_Recall@1)`.

An image query succeeds if its first ranked caption is one of that image's five captions. A text query succeeds if its first ranked image is its associated image. Equal similarities are ordered by lower gallery row index, in the relevant retrieval direction. Both directions' Recall@5, Recall@10, and median first-correct rank are diagnostics; rank is one-based. Invalid shapes, non-floating outputs, and nonfinite entries are interface failures, not low-quality valid models. Improvement over the starter is not guaranteed and may be negative.

The verifier uses the unchanged RootFactory/Worker boundary: no candidate import into the parent, data-only framed NPZ inputs without pickle, and bounded JSON score responses. A 32-by-5000 response fits the 16 MiB protocol ceiling. Empty-batch dtype is validated. Labels and result files remain parent-owned. The host's standard Harbor reward adapter must write the independently computed primary fraction; candidate code does not write rewards.

## Development entrypoint and assembly prerequisite

The public development interface reserved for host assembly is:

```sh
python /task/public/evaluate.py --submission /submission --split dev --output /tmp/dev-result.json
```

It must use the same CPU worker lifecycle, fresh public-train fit, seed, interface validation, and independent metric as final evaluation, with public dev as the query collection. It should report the primary fraction and the diagnostics above. Do not run final evaluation during development.

The caller supplies the evaluator, metric, candidate worker, unchanged runtime primitives, and reward adapter separately. Their code and evaluator CLI were not included in this implementation input. The command above is an integration requirement, not a claim that an evaluator has already been installed or tested. In particular, host assembly must expose its public development evaluator under `/task/public`, in addition to the stated verifier-side copies under `/tests/public`. Image release is blocked until that integration and a real development run succeed.
