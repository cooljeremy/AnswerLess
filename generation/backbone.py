import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def render(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


class Backbone:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
        self.model = AutoModelForCausalLM.from_pretrained(cfg["backbone"], torch_dtype="auto",
                                                         device_map="auto")
        if cfg.get("adapter"):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, cfg["adapter"])
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, prompt, limit=None):
        text = render(self.tokenizer, prompt)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        temperature = self.cfg["temperature"]
        options = {"temperature": temperature} if temperature > 0 else {}
        ids = self.model.generate(**inputs, max_new_tokens=limit or self.cfg["max_new_tokens"],
                                  do_sample=temperature > 0, **options)
        return self.tokenizer.decode(ids[0, inputs.input_ids.size(1):], skip_special_tokens=True).strip()
