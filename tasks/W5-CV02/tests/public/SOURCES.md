# Source attribution and identities

Images and segmentation trimaps are from the Oxford-IIIT Pet Dataset by the Visual Geometry Group, University of Oxford: https://www.robots.ox.ac.uk/~vgg/data/pets/ . The supplied task source identifies the dataset as CC-BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/ . Retain this attribution and the acquired source identities when redistributing derived task data. The task's resized images, masks, and feature arrays are derived from those data.

The image/label source is Hugging Face repository `timm/oxford-iiit-pet`, immutable revision `089695c834a7deb60505b7cc506672db1c31a6aa`:

| File | Bytes | SHA-256 (LFS object identity) |
| --- | ---: | --- |
| data/train-00000-of-00001.parquet | 377611203 | b9ff432b33c77f4b50014684f25686a1cd523090686571743a6b7a257af27422 |
| data/test-00000-of-00001.parquet | 412654113 | 0997d4744ee6740e96f17f56b40b97c70076a4e4dad565bc63d0ffd03906f754 |

The official annotation archive is `https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz`. Its approved immutable checksum was not supplied with the task. Author-side acquisition must establish and approve that identity before building assets; the builder does not download it or substitute an archive. Its approved hash and actual byte count are recorded in the generated manifest. Joins use the parquet `image_id`, removing a terminal `.jpg` if present, and the exact archive member `annotations/trimaps/<image_id>.png`. Labels are retained, not inferred from names or relabeled.

The feature extractor uses torchvision 0.20.1 ResNet18 ImageNet1K_V1, weight artifact `resnet18-f37072fd.pth`, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Canonical download identity: `https://download.pytorch.org/models/resnet18-f37072fd.pth`. No backbone weights are needed in the agent or submitted solution; all feature extraction occurs author-side. No independent claim about pretrained-weight training-data coverage or license verification is made here.

Generated `manifest.json` records actual source hashes, public array hashes, shapes, counts, ranges, extraction conventions, and class-split counts. It does not disclose private IDs, private class assignments, or author split seeds. Author-only acquisition and extraction evidence is retained outside the agent image.
