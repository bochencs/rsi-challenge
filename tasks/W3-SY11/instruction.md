Our training stack spends too much time on small GPU operations between the larger matrix multiplications. Improve the three functions in `/submission/kernels.py` across changing batch sizes and feature dimensions. They cover residual RMS normalization, SwiGLU with backward gradients, and cross entropy with logits gradients. The existing PyTorch implementation is in `/app/starter/kernels.py`.

Keep the interfaces and numerical behavior in `/app/CONTRACT.md`, including input preservation and support for both fp16 and bf16. You have one H100 or RTX PRO 6000 and 100 minutes, including compilation. The score compares steady-state speed against the starter across different shapes after checking the outputs.

Run `python /app/evaluate.py --help` for the development check. Leave `kernels.py` and any source modules it imports in `/submission`; the implementation must work without network access or saved answers.
