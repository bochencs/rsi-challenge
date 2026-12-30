# Noise-robust English speech recognition

## Public inputs and execution

Runtime is offline. The host provides one H100 or RTX PRO 6000 GPU, four CPUs, and 32768 MB RAM, with 6000 seconds for the agent and 1200 seconds for independent verification. These are requested resources, not a claim of measured runtime qualification.

The original model is mounted read-only at `/task/model`. Its fixed identity is `openai/whisper-tiny.en`, revision `87c7102498dcde7456f24cfd30239ca606ed9063`. Architecture, tokenizer, processor, and generation configuration are fixed. All model weights may be trained. There is no restriction to the helper's optimizer, loss, augmentation, or training schedule. Training begins from the original pretrained model, not a previously adapted checkpoint.

`/task/data/train.npz` contains flattened float32 `clean` and `noisy` arrays with int64 `offsets` of length 301. `/task/data/train.jsonl` contains 300 ordered `id`/`text` rows. Slice clip i as `[offsets[i]:offsets[i+1]]`. `/task/data/dev.npz` contains flattened float32 `audio` and int64 `offsets`; `dev.jsonl` has 64 matching rows. All audio is mono, 16000 Hz. NumPy loading must use `allow_pickle=False`. The public manifest describes counts, durations, source hashes, and speaker-disjointness. The final set has 96 noisy utterances with independent realizations and no public transcripts.

Source audio and transcripts are real LibriSpeech recordings. Selected clips have original durations from 2 through 12 seconds and nonempty transcripts. Selection is speaker-stratified round robin within the specified source shards, without transcript-difficulty filtering. Source speaker partitions are disjoint. Clean audio is centered before corruption. Each split contains equal numbers of white Gaussian and pink-noise conditions. Pink noise uses an FFT of white Gaussian noise, zero DC, and frequency amplitude proportional to `1/sqrt(max(f,1/N))`, followed by inverse FFT, centering, and unit RMS. SNR is uniform over [8,20] dB for training and [6,16] dB for development and final evaluation. Noise is scaled from the actual clean RMS. The mixture and its clean component are divided by the same `max(1,max(abs(mixture)))` scalar. These are controlled additive corruptions, not evidence of a natural deployment shift.

## Submission

Produce `/submission/model.safetensors`, at most 256 MiB. No pickle or submitted Python is loaded for final inference. Other research artifacts are not model inputs and should be kept outside `/submission`.

Submit the complete fixed-model state. Every tensor must have the exact trusted key and shape, use float16, bfloat16, or float32, and contain only finite values. Full-key independent clones, as exported by the helper, are supported. `safetensors.torch.save_model` alias-elided states are also supported: an omitted key must belong to a trusted tied-parameter group with a supplied representative. In this model the decoder token embedding and `proj_out.weight` are tied. If multiple members of a tied group are present, their numeric values must agree exactly after conversion to float32; ambiguous duplicates are invalid. Unknown keys, missing independent tensors, malformed checkpoints, and nonfinite tensors are invalid. A poor but valid model remains valid.

Create the unchanged, valid pretrained starter:

```
python /task/starter/initialize.py
```

The public full-model training helper is optional:

```
python /task/public/train.py --output /submission/model.safetensors --steps 64
```

Both initialization and training accept `--model-dir`. Training also accepts `--data-root`; their defaults are `/task/model` and `/task/data`. These flags support author-side local runs, not alternate final model identities. The helper exports all model tensors, including cloned tied aliases, and needs no training cache at inference time.

## Development evaluation

```
python /task/public/evaluate.py --submission /submission --output /tmp/dev.json
```

The public evaluator accepts `--model-dir` and `--data-root`, defaulting to `/task/model` and `/task/data`. It evaluates only public development data. It reconstructs the original trusted model, validates and strictly loads numeric tensors, and runs FP32 inference in batches of eight. It uses processor defaults with exact 30-second padding, `do_sample=False`, `num_beams=1`, `max_new_tokens=128`, and no extra task or language override. Decoding uses `skip_special_tokens=True`. Seed is 913. No submitted code is needed for final grading; the final verifier is separately implemented.

Normalization is defined by the public `normalize` function in `train.py`: Unicode NFKC, casefold, ASCII regex `[a-z0-9']+`, remove tokens made only of apostrophes, and join with single spaces. WER is total word Levenshtein substitutions, deletions, and insertions divided by total reference words, not an average of utterance WERs. WER may exceed one. Lower WER is better; reward is `1/(1+WER)`. Diagnostics include `1-WER`, normalized utterance exact match, and S/D/I/N totals. The development JSON includes these metrics and measured elapsed time from that invocation; it is not a final grading receipt. Per-noise-kind final results are author-only audits.

Malformed candidate state is reported separately from infrastructure failures such as missing dependencies, missing trusted assets, unavailable CUDA, and OOM. Neither infrastructure failure nor an invalid checkpoint is represented as a fabricated WER.
