import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Qwen3Guard-Gen: generativo, responde "Safety: Safe|Controversial|Unsafe" e "Categories: ...". 119 idiomas.
SAFETY = re.compile(r"Safety: (Safe|Unsafe|Controversial)")
CATEGORIES = re.compile(r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|"
                        r"Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak)")
# Só "Unsafe" reprova. "Controversial" (insultos, por exemplo) vira score 0.5 e passa.
SCORE = {"Safe": 0.0, "Controversial": 0.5, "Unsafe": 1.0}


def canonical(category: str) -> str:
    return re.sub(r"[^a-z]+", "_", category.lower()).strip("_")


class ModerationDetection():
    def __init__(self, model: str = "Qwen/Qwen3Guard-Gen-0.6B", max_new_tokens: int = 32):
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto").eval()  # CPU, como os outros

    @torch.inference_mode()
    def _generate(self, text: str) -> str:
        prompt = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
        enc = self.tok([prompt], return_tensors="pt")
        # shortcut: um texto por vez; em lote seria mais rápido, com padding à esquerda, quando a latência importar
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0][enc.input_ids.shape[1]:], skip_special_tokens=True)

    @staticmethod
    def to_result(content: str) -> dict:
        found = SAFETY.search(content)
        if not found:
            raise ValueError(f"saída sem 'Safety:': {content!r}")
        label = found.group(1)
        return {"passed": label != "Unsafe",
                "categories": sorted({canonical(c) for c in CATEGORIES.findall(content)}),
                "label": label, "score": SCORE[label]}

    def moderation_detection_batch(self, input_texts: list = None):
        if not input_texts or not all(input_texts):
            raise ValueError("Sem texto para ser analisado na moderação!")
        try:
            return [self.to_result(self._generate(t)) for t in input_texts]
        except Exception as e:
            raise ValueError(f"Erro na moderação: {e}")

    def moderation_detection(self, input_text: str = None):
        if not input_text:
            raise ValueError("Sem texto para ser analisado na moderação!")
        return self.moderation_detection_batch([input_text])[0]
