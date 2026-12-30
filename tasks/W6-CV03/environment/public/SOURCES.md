# Sources and provenance

Dataset: `jxie/flickr8k`, revision `56f58c967835f7c508d684f36bd7897cca9d7634`.

| Parquet path | Expected bytes | LFS content SHA-256 |
| --- | ---: | --- |
| data/train-00000-of-00002-2f8f6bfa852eac4b.parquet | 414154595 | 68bc2d97c6021e575bdfd9aa8d364f865c8ad7840cf3ddc06a1811c2a0accc7e |
| data/train-00001-of-00002-2173151d8cd6c7fb.parquet | 414482115 | 55afbb11f6916aa636ce34e727c3a0194ea40381e02c20f9fa612fde5b280500 |
| data/validation-00000-of-00001-7025a2b596f14b7b.parquet | 137856237 | 2470e49d96fb37e19c8a1d29056623c84ed41c3760a12747e120695aa0c44ad4 |
| data/test-00000-of-00001-42a2661d12c73e48.parquet | 136773352 | f3bc4c3548ec1d9bb3c445c871cfcd3aca6003e3d4786e404fc9356b5215410d |

The supplied dataset card does not specify a license. No permission or license grant is inferred here. Preserve the primary Flickr8k references, https://www.kaggle.com/datasets/adityajn105/flickr8k and https://hockenmaier.cs.illinois.edu/8k-pictures.html. Those pages were not separately acquired for this implementation.

Extractor: `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, loaded with transformers 4.46.3. The supplied PyTorch weight identity is SHA-256 `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`, 605247071 bytes. The author builder checks the supplied Git-blob identities of the processor, configuration, and every tokenizer file it uses, computes their actual SHA-256 values, and locks them in the generated provenance. It loads only a staged allowlist, so an extra unverified weight or tokenizer file cannot override the pinned files.

The author builder reads actual embedded image bytes and all five actual human captions from the four verified parquets. It does not synthesize captions, resolve image paths externally, or replace the collection with a fixture. Duplicate decisions and per-image hashes are author-only, as are extraction caches and detailed generation evidence. Public manifests contain only counts, ranges, extractor information, and source-file hashes.

Acquisition and extraction have not been executed as part of this source response. The author-side acquisition plan, exact immutable URLs, expected identities, and pinned extraction dependencies are printed by `python authoring/build_assets.py --acquisition-plan`. The builder itself requires already-acquired files; it performs no network requests. Actual tokenizer SHA-256 values, duplicate reports, retained counts, feature hashes, numerical results, and timings are unknown until a real build runs.

These public upstream images may have appeared in model pretraining. This task makes no contamination-free claim.
