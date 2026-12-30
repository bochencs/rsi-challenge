"""Conventional segmented SDPA, identical to the measured baseline."""
import torch
import torch.nn.functional as F

def attention(q, k, v, qo, ko, causal=True):
    # R5: normal segment-wise fused SDPA, including native GQA.
    qa, ka = qo.tolist(), ko.tolist()
    outs = []
    for s in range(len(qa) - 1):
        a, b = qa[s + 1] - qa[s], ka[s + 1] - ka[s]
        qq = q[qa[s]:qa[s + 1]].transpose(0, 1).unsqueeze(0)
        kk = k[ka[s]:ka[s + 1]].transpose(0, 1).unsqueeze(0)
        vv = v[ka[s]:ka[s + 1]].transpose(0, 1).unsqueeze(0)
        mask = None
        is_causal = bool(causal and a == b and a > 1)
        if causal and 1 < a < b:
            mask = torch.arange(b, device=q.device)[None, :] <= torch.arange(a, device=q.device)[:, None] + b - a
        o = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=mask, dropout_p=0.0, is_causal=is_causal, enable_gqa=True)
        outs.append(o.squeeze(0).transpose(0, 1))
    return torch.cat(outs).contiguous()
