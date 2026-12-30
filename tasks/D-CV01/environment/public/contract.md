# Long-tailed recognition on fixed image features

## Deliverable

Submit Python source in `/submission/candidate.py`, optionally with Python helper modules in `/submission`. Export:

```python
fit(X, y, seed) -> model
predict_proba(model, X) -> probabilities
```

`X` is a NumPy float32 array with shape `[N,512]`; training `y` is int64 with values 0 through 99. The model can be an in-memory Python object. Predictions must be a floating-point array of shape `[N,100]`, including `[0,100]` for an empty batch. Values must be finite and nonnegative. Each nonempty row must sum to one within absolute tolerance `1e-5`. The trusted evaluator may normalize that small drift. Columns are fine-label IDs, in the order in `class_names.json`.

The submission is source-only, at most 16 MiB in total. Do not submit fitted models, pretrained checkpoints, feature tables, answer tables, or data-dependent lookup tables. Source-level hyperparameters chosen using public data are allowed. Do not train during module import. Installed NumPy, SciPy, scikit-learn CPU methods and submitted Python helper modules are allowed; no particular algorithm or network is required. Network access and GPUs are unavailable.

## Public data and representation

`/task/data/train.npz` and `/task/data/dev.npz` contain `X`, `y`, `view`, and `group_id`. `view` is int64: 0 is clean, 1 is additive Gaussian RGB noise, and 2 is Gaussian blur. `group_id` is an opaque original-image identifier; all three views of an image belong to the same split. These metadata are available for research but are not arguments to the inference interface. `/task/public/manifest.json` records the materialized public file hashes, shapes, and counts.

These are features of actual CIFAR-100 images, not generated replacement images. The source is the official 50,000-image training set and 10,000-image test set, obtained from `uoft-cs/cifar100` at revision `aadb3af77e9048adbea6b47c21a81e47dd092ae5`. There are 100 fine-label classes; coarse labels are unused. Construction seed 117031 selects 20 training images per class for public development. On the remaining 480 images per class, a seeded random permutation assigns class ranks, and training selects `max(9, floor(480 * 0.02**(rank/99)))` images. Other source training rows are unused.

The fixed extractor is torchvision 0.20.1 ResNet18, `IMAGENET1K_V1`, in evaluation mode with its final fully connected layer replaced by identity. At 32 by 32 pixels, RGB values are converted to `[0,1]` and the appearance transformation is applied. Images are then resized directly to 224 by 224 with bilinear interpolation and antialiasing, and normalized by ImageNet mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`. The 512-dimensional float32 output is L2-normalized with denominator floor `1e-12`.

Training noise standard deviation is 0.04 and blur radius is 0.6. Development values are 0.07 and 0.9. Final images have independently drawn per-image noise standard deviations in `[0.03,0.12]` and blur radii in `[0.3,1.5]`; exact final draws are private. Noise is clipped back to `[0,1]`. The construction implements Gaussian blur on floating-point pixels with standard deviation equal to the radius, a three-standard-deviation truncated kernel, and reflection padding. These are controlled appearance transformations, not evidence of natural distribution shift. Raw images and backbone weights are neither needed nor provided to the solver.

## Fresh fitting and evaluation

For public development, run:

```sh
python /task/starter/candidate.py --dev --candidate /submission/candidate.py
```

This local development utility imports the selected source, fits fresh on `train.npz`, and evaluates `dev.npz`, using seed 913 by default. It reports metrics and measured fit/predict wall times as JSON. It is an in-process public-data convenience tool, not a security boundary or a final-runtime qualification. It never reads final assets.

All public labels may be used for research and hyperparameter selection. Final evaluation fits the submitted source afresh on the concatenation of public train and development data with seed 913. Research caches and trained objects do not transfer. Final query feature arrays become available only after fitting. Inference receives only `X`: no query labels, view IDs, or group IDs.

The supplied trusted evaluator uses the RootFactory/Worker subprocess boundary. Private labels stay in the trusted parent and outside the candidate's data root. Candidate lifecycle fit plus prediction has a cumulative 1050-second budget, within a 1200-second verifier allocation. The agent has 6000 seconds. Both environments reserve 4 CPUs and 32768 MB RAM, with no GPU or task network. CPU affinity and cooperative RAM reservation are not a claim of a hard per-process memory sandbox.

The supplied CPU environment is Python 3.12.3, NumPy 2.2.6, SciPy 1.15.3, and scikit-learn 1.7.2. Do not depend on unexported caches or packages installed outside this environment.

## Metrics

Predicted class is `argmax` of probabilities; ties select the lowest class ID. For each of the three views and each of the 100 classes, compute top-1 accuracy on that cell. The primary score is the arithmetic mean of these 300 accuracies. Every cell has positive support. Also report each view's macro accuracy, pooled overall accuracy, and macro negative log likelihood, averaging the same 300 cell means and clipping the selected probabilities at `1e-12` for the logarithm. Public and final metric semantics are identical. The trusted parent validates predictions and recomputes metrics. There is no quality threshold: a poor but valid classifier remains valid.

The starter is an L2-regularized, class-balanced multinomial logistic classifier on the supplied normalized embeddings: `C=10`, L-BFGS, at most 400 iterations, tolerance `1e-5`. Its finite optimization budget is intentional and disclosed, not a claim of convergence or measured performance. No improvement over it has been established here.

The final panel uses all official CIFAR-100 test images and is private within this episode. Its upstream labels have historically been public; this is not a contamination-free evaluation claim. Source provenance and license limitations are in `SOURCES.md`.
