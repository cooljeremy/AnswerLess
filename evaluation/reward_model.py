import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class RewardModel:
    def __init__(self, name):
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, device_map="auto").eval()

    @torch.inference_mode()
    def __call__(self, question, answer):
        messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        ids = self.tokenizer.apply_chat_template(messages, return_tensors="pt").to(self.model.device)
        return self.model(input_ids=ids).logits.item()
