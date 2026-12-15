import torch
import torch.nn.functional as F


def sequence_logp(model, ids, attention, mask):
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits[:, :-1]
    selected = mask[:, 1:].bool()
    values = -F.cross_entropy(logits[selected].float(), ids[:, 1:][selected], reduction="none")
    return torch.zeros_like(mask[:, 1:], dtype=values.dtype).masked_scatter(selected, values).sum(1)


def dpo_loss(policy, reference, beta):
    advantage = policy - reference
    return -F.logsigmoid(beta * (advantage[0::2] - advantage[1::2])).mean()
