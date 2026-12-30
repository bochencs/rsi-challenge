# Few-shot pet foreground segmentation

Submit `/submission/candidate.py`, exporting these Python functions:

```python
meta_fit(images, masks, seed) -> base_state
adapt(base_state, support_images, support_masks, seed) -> episode_state
predict(episode_state, query_images) -> probabilities
```

Additional source helpers may accompany it under `/submission`. The complete source submission must be at most 16 MiB. Do not submit fitted arrays, checkpoints, normalizers, indexes, or fit caches. States returned by your functions may contain fitted arrays: they are constructed afresh inside evaluation and are not submission artifacts. Imports must not launch expensive training.

## Inputs and outputs

`images`, `support_images`, and `query_images` are dictionaries with `features` and `rgb` arrays in matching row order:

| Key | Shape | Type and meaning |
| --- | --- | --- |
| `features` | `[N,16,16,128]` | float32, frozen ResNet18 layer2 features, channelwise L2 normalized with denominator at least 1e-12 |
| `rgb` | `[N,64,64,3]` | float32 RGB in [0,1] |

Masks have shape `[N,64,64]`, dtype int8: foreground 1, background 0, ignored border -1. These map directly from official trimap values 1, 2, and 3 respectively. Ignore pixels with value -1 during fitting and scoring. No image identifiers, breeds, or query labels are passed to the candidate. Support masks are explicitly available.

`predict` returns finite float probabilities of shape `[N,64,64]`, in [0,1]. Empty query batches must return shape `[0,64,64]`. Predictions are requested in batches of two in the listed episode order. Each episode receives a fresh copy of the same fitted base state; modifications within an episode do not carry to another episode. Only the supplied support labels may be used for adaptation.

The extractor independently resizes each original RGB image to 64×64 for the RGB array and 128×128 for the backbone, using Pillow bilinear interpolation without augmentation or aspect-preserving padding. Trimaps use nearest-neighbor resizing to 64×64. The 128×128 input uses ImageNet mean/std normalization. The backbone is torchvision 0.20.1 ResNet18 with ImageNet1K_V1 weights, in evaluation/no-grad mode. Features are taken after layer2 and transposed to channels-last. These two grids describe the same full-image extent.

## Fitting and episodes

Public data are `/task/data/base.npz`, `/task/data/dev.npz`, and `/task/public/episodes.json`. Both NPZ files have exactly `features`, `rgb`, and `masks`, without pickle objects. Base contains 576 images: 24 official training images from each of 24 breeds. Development contains six support candidates from official training and twelve queries from official testing for each of six different breeds: 108 images total.

Development episodes contain `support`, `query`, `shotcount`, `episode_id`, and `breedgroup`. The first two are integer row-index lists into dev.npz. Each breed has four episodes: two support permutations for each of one shot and five shots. All four share the same twelve query images. `breedgroup` is an opaque grouping key, not a semantic breed label. Treat these repeated queries as grouped observations, not independent new test images.

Final evaluation has seven different, previously unseen breeds and 28 episodes with the same construction. It performs one fresh `meta_fit` on exactly 684 labeled images: base plus all public development support/query images. It then restores an independent copy of the fitted base state inside the untrusted worker before each `adapt`; base-state serialization, if used, remains wholly inside that worker. No fit cache from development transfers to final evaluation. Each episode starts without state accumulated from other episodes. Final query masks remain with the trusted parent. The candidate receives support images and masks, followed only by query images. The trusted parent never imports candidate code or loads candidate pickle objects.

## Development evaluation

Run:

```sh
python /task/public/evaluate.py --submission /submission --output /tmp/dev.json
```

The host-supplied public evaluator must implement this entrypoint using the same worker boundary, output checks, metric, and state-reset behavior as final evaluation. Development fits only on base.npz. Development feedback is not a prediction of final performance.

## Metric

At probability >= 0.5, predict foreground. For each query, compute foreground intersection over union over nonignored pixels. A zero union scores 1. Average equally across the twelve queries, then four episodes within each breed group, then breed groups. The reward is this raw mean IoU, higher is better. Pixel accuracy and foreground Dice are diagnostics, using the same hierarchy; zero denominators score 1. There is no threshold gate or model judge. Shape, range, and finite-value violations are invalid submissions rather than merely poor scores. The trusted parent independently computes metrics from its masks.

## Runtime and permitted methods

Final candidate execution has 1050 seconds total for the one meta-fit and all 28 adaptations/predictions. The verifier has 1200 seconds overall. CPU allocation is four cores with 32768 MB memory reservation, no GPU and no network. The runtime boundary's supplied resource semantics apply; this is not a claim of an additional hard memory sandbox. The agent has 6000 seconds.

The canonical numerical environment is Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3, and scikit-learn 1.7.2. NumPy/SciPy/scikit-learn CPU methods and source helpers are allowed; there is no imposed segmentation algorithm. The host supplies unchanged RootFactory/Worker and data-only IPC. Inputs cross as non-pickle NPZ data, and prediction responses use bounded JSON frames under 16 MiB. Fitted states never cross into the trusted parent.

The ImageNet backbone is fixed; this is not end-to-end backbone training. Held-out pet breeds are unseen in task meta-training, but the pretrained backbone is not asserted to be contamination-free. See SOURCES.md and manifest.json for acquired source identities and public asset receipts.
