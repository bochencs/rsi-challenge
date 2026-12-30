# Source provenance

## CIFAR-100

Primary source: Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009, and the CIFAR dataset page at https://www.cs.toronto.edu/~kriz/cifar.html . Preserve the original dataset attribution and any applicable upstream terms when distributing derived features. No dataset license is inferred or invented here.

The approved transport is Hugging Face repository `uoft-cs/cifar100`, immutable revision `aadb3af77e9048adbea6b47c21a81e47dd092ae5`:

| Repository path | Bytes | SHA-256 of actual parquet payload (LFS object identity) |
| --- | ---: | --- |
| `cifar100/train-00000-of-00001.parquet` | 118518617 | `694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23` |
| `cifar100/test-00000-of-00001.parquet` | 23772751 | `98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68` |

The builder verifies the payload sizes and SHA-256 values, not Git pointer-file hashes. It reads `img` embedded bytes and `fine_label`, and does not use `coarse_label`.

## Fixed extractor

The approved backbone is torchvision 0.20.1 `resnet18`, weights `IMAGENET1K_V1`, filename `resnet18-f37072fd.pth`, 46830571 bytes, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. No backbone weights are included in the agent environment. They are an author-side construction input only.

Torchvision source is distributed under its BSD 3-Clause license. Its source copyright and license text, which must be retained when redistributing covered source or binaries, are:

> BSD 3-Clause License
>
> Copyright (c) Soumith Chintala 2016,
> All rights reserved.
>
> Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
>
> * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
> * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
> * Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

That code license does not establish a license for CIFAR images or for every upstream weight-training source. No additional such license is asserted here.

## Construction and evaluation limitations

The author construction tool verifies local acquired bytes and writes measured hashes and counts only after materialization. Public feature hashes are in `manifest.json`; private source-row mappings and extraction receipts are retained author-side, never copied into the agent image. Controlled Gaussian noise and blur are explicitly generated transformations of real images. They are not newly sampled natural-distribution-shift observations. The official test labels are historically public upstream.
