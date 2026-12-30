# Source identities and attribution

Audio/transcripts: `openslr/librispeech_asr` at revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, based on LibriSpeech, http://www.openslr.org/12. Dataset license supplied by the task specification: CC-BY-4.0. Credit: Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015. The prepared data are selected and additively corrupted derivatives; transcripts are preserved.

Only these source shards are used:

| Split | Repository path | Bytes | SHA-256 (supplied LFS identity) |
|---|---|---:|---|
| train | all/train.clean.100/0000.parquet | 469629285 | 3098c6e44d1d49f8c62bd123775f1c492bda2cabd80f3ee70fe7800572371401 |
| dev | all/validation.clean/0000.parquet | 341833540 | c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770 |
| final | all/test.clean/0000.parquet | 350452636 | 7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0 |

Model: `openai/whisper-tiny.en` at revision `87c7102498dcde7456f24cfd30239ca606ed9063`. Model license supplied by the task specification and its model card: Apache-2.0. The required `model.safetensors` has 151060136 bytes and SHA-256 `db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad`. The original model card is `README.md`, 14861 bytes, Git blob SHA-1 `2c16aa1960e7364fb763e2e7f61f617909e9cee0`. The public helper checks that card and all required configuration/tokenizer files against the supplied Git blob identities before use. Git blob SHA-1 is computed over `blob <length>\0` followed by file bytes; it is not a raw-file SHA-256. No raw-file SHA-256 for these small files was supplied, and none is invented here.

All trusted model files must be materialized by the host in the shared immutable asset directory, not obtained over the network at runtime. The helper never loads the repository's `.bin`, TensorFlow, or Flax weights. Derived checkpoints require only the immutable model files and the submitted safetensors file, not an external cache.

The original dataset card has not been supplied with a verifiable immutable identity. Preservation of that card is a release blocker for host asset assembly; this attribution file is not a substitute for the original card. Source bytes, generated counts, schema inspections, and runtime measurements have not been observed merely by supplying this implementation.
