from peft import LoraConfig, get_peft_model
from transformers import set_seed
from generation.backbone import Backbone
from .preference import pairs
from .trainer import fit


def train(rows, model_cfg, cfg, reading_model, output):
    set_seed(cfg["seed"])
    examples = [pair for row in rows if row.get("split", "train") == "train"
                and row["community"] not in cfg["held_out"]
                for pair in pairs(row, reading_model, cfg["margin"])]
    if not examples:
        raise ValueError("Empty training split or no qualifying preference pairs")
    base = Backbone(dict(model_cfg, adapter=None))
    adapter = LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=2 * cfg["rank"],
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    policy = get_peft_model(base.model, adapter)
    steps = fit(policy, base.tokenizer, examples, cfg)
    policy.save_pretrained(output)
    base.tokenizer.save_pretrained(output)
    return steps
