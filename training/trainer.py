import random
import torch
from generation.backbone import render
from .dpo_loss import sequence_logp, dpo_loss


def encode_pair(pair, tokenizer, limit, device):
    prefix = tokenizer.encode(render(tokenizer, pair["prompt"]), add_special_tokens=False)
    texts = [pair["chosen"], pair["rejected"]]
    responses = [tokenizer.encode(t, add_special_tokens=False) + [tokenizer.eos_token_id] for t in texts]
    width = len(prefix) + max(map(len, responses))
    if width > limit:
        return None
    ids = torch.full((2, width), tokenizer.eos_token_id, device=device, dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids)
    for i, response in enumerate(responses):
        n = len(prefix) + len(response)
        ids[i, :n] = torch.tensor(prefix + response, device=device)
        attention[i, :n] = 1
        mask[i, len(prefix):n] = 1
    return ids, attention, mask


def fit(model, tokenizer, pairs, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
    rng = random.Random(cfg["seed"])
    steps = 0
    for epoch in range(cfg["epochs"]):
        rng.shuffle(pairs)
        for pair in pairs:
            batch = encode_pair(pair, tokenizer, cfg["max_length"], model.device)
            if batch is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad(), model.disable_adapter():
                reference = sequence_logp(model, *batch)
            model.train()
            loss = dpo_loss(sequence_logp(model, *batch), reference, cfg["beta"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite DPO loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            steps += 1
    if not steps:
        raise ValueError("No usable preference pairs within length limit")
    return steps
