Our serving batches mix long prefills with short decode steps, and the attention path spends too much time handling each sequence separately. Improve `/submission/candidate.py` for the variable-length batches in this task. The starter calls PyTorch SDPA one sequence at a time.

Preserve the exact `attention` interface, grouped-query head mapping, and right-aligned causal semantics in `/opt/task/CONTRACT.md`. Sequence lengths and batch composition change; approximation or dropping tokens is not allowed. You have one H100 or RTX PRO 6000 and two hours, including compilation.

Run `python /opt/task/evaluate.py --help` for the development check. The score compares latency with the starter across prefill, decode, and cross-attention workloads after numerical validation. Leave your implementation and any required Python helpers in `/submission`.
