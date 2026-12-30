"""Shared within-document evaluator; no reward-file or final-grader logic."""
import math
import time
import numpy as np
from .data import DOMAINS
from .policy import require


def document_windows(content):
    """Content excludes EOS. Yield real x/y arrays, each of length 1..256."""
    n = len(content)
    require(n > 0, 'empty evaluation document')
    for begin in range(0, n, 256):
        count = min(256, n - begin)
        x = np.asarray(content[begin:begin + count], dtype=np.int64)
        y = np.empty(count, dtype=np.int64)
        real_end = min(begin + count + 1, n)
        copied = real_end - (begin + 1)
        if copied:
            y[:copied] = content[begin + 1:real_end]
        if copied < count:
            y[copied:] = 0
        yield x, y


def evaluation_batches(dataset, domain, batch_size=32):
    x = np.zeros((batch_size, 256), dtype=np.int64)
    y = np.zeros_like(x)
    mask = np.zeros_like(x, dtype=np.bool_)
    used = 0
    for index, row in enumerate(dataset.rows):
        if row['domain'] != domain:
            continue
        for real_x, real_y in document_windows(dataset.document(index)):
            count = len(real_x)
            x[used, :count], y[used, :count] = real_x, real_y
            mask[used, :count] = True
            used += 1
            if used == batch_size:
                yield x, y, mask
                x = np.zeros((batch_size, 256), dtype=np.int64)
                y = np.zeros_like(x)
                mask = np.zeros_like(x, dtype=np.bool_)
                used = 0
    if used:
        yield x[:used], y[:used], mask[:used]


def aggregate(domain_results):
    require(set(domain_results) == set(DOMAINS), 'exactly two evaluation domains')
    losses = []
    for domain in DOMAINS:
        result = domain_results[domain]
        count = result['target_count']
        require(type(count) is int and count > 0, 'empty evaluation domain')
        loss = result['negative_log_likelihood_sum'] / count
        require(math.isfinite(loss), 'nonfinite domain NLL')
        losses.append(loss)
    return math.fsum(losses) / 2.0


def evaluate_model(model, dataset, budget, device='cuda'):
    import torch
    import torch.nn.functional as F
    started = time.monotonic()
    budget.tick('evaluation_start')
    model.eval()
    results = {}
    with torch.inference_mode():
        for domain in DOMAINS:
            numerators, count = [], 0
            for x_np, y_np, mask_np in evaluation_batches(dataset, domain):
                budget.tick('evaluation_' + domain)
                x = torch.from_numpy(x_np).to(device)
                y = torch.from_numpy(y_np).to(device)
                mask = torch.from_numpy(mask_np).to(device)
                positions = torch.arange(256, device=device).expand(x.shape[0], -1)
                # No autocast: model parameters, forward and cross entropy are FP32.
                with torch.autocast(device_type=torch.device(device).type, enabled=False):
                    logits = model(input_ids=x, attention_mask=mask.to(torch.int64),
                                   position_ids=positions, use_cache=False,
                                   return_dict=True).logits
                    losses = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                             y.reshape(-1), reduction='none').reshape_as(y)
                total = losses.masked_select(mask).to(torch.float64).sum().item()
                require(math.isfinite(total), 'nonfinite evaluation numerator')
                numerators.append(total)
                count += int(mask_np.sum())
                del logits, losses, x, y, mask, positions
            require(count == dataset.manifest['target_counts'][domain],
                    'evaluation target accounting')
            total = math.fsum(numerators)
            results[domain] = {'target_count': count,
                               'negative_log_likelihood_sum': total,
                               'nll': total / count}
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize()
    budget.tick('evaluation_completed')
    loss = aggregate(results)
    return {'domains': results, 'aggregate_nll': loss,
            'exp_negative_aggregate_nll': math.exp(-loss),
            'elapsed_seconds': time.monotonic() - started}
