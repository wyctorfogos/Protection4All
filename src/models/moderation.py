import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["harassment", "harassment_threatening", "hate", "hate_threatening", "self_harm",
          "self_harm_instructions", "self_harm_intent", "sexual", "sexual_minors", "violence",
          "violence_graphic", "self-harm", "sexual/minors", "hate/threatening", "violence/graphic",
          "self-harm/intent", "self-harm/instructions", "harassment/threatening"]


def canonical(label: str) -> str:
    return label.replace("/", "_").replace("-", "_")


class ModerationDetection():
    def __init__(self, model: str = "ifmain/ModerationBERT-ML-En", threshold: float = None, max_length: int = 128):
        self.threshold = threshold if threshold is not None else float(os.getenv("MODERATION_THRESHOLD", 0.5))
        self.batch_size = int(os.getenv("INFERENCE_BATCH_SIZE", 8))
        self.max_length = max_length  # o modelo foi treinado com 128 tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).eval()  # CPU, como os outros
        if self.model.config.num_labels != len(LABELS):
            raise ValueError(f"{model} tem {self.model.config.num_labels} saídas, esperado {len(LABELS)}")

    @torch.inference_mode()
    def moderation_detection_batch(self, input_texts: list = None):
        if not input_texts or not all(input_texts):
            raise ValueError("Sem texto para ser analisado na moderação!")
        try:
            results = []
            for i in range(0, len(input_texts), self.batch_size):
                enc = self.tok(input_texts[i:i + self.batch_size], padding=True, truncation=True,
                               max_length=self.max_length, return_token_type_ids=False, return_tensors="pt")
                for probs in torch.sigmoid(self.model(**enc).logits).tolist():
                    scores = {}
                    for label, p in zip(LABELS, probs):
                        key = canonical(label)
                        scores[key] = max(scores.get(key, 0.0), p)
                    categories = sorted(k for k, p in scores.items() if p >= self.threshold)
                    results.append({"passed": not categories, "categories": categories,
                                    "label": max(scores, key=scores.get), "score": max(scores.values())})
            return results
        except Exception as e:
            raise ValueError(f"Erro na moderação: {e}")

    def moderation_detection(self, input_text: str = None):
        if not input_text:
            raise ValueError("Sem texto para ser analisado na moderação!")
        return self.moderation_detection_batch([input_text])[0]