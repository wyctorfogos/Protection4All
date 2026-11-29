import os

from transformers import pipeline

class ToxicLanguageDetection():
    # threshold: argumento > TOXIC_THRESHOLD (env) > 0.5
    def __init__(self, model:str="Horizon-Labs/multilingual-toxicity-base", threshold:float=None):
        self.threshold = threshold if threshold is not None else float(os.getenv("TOXIC_THRESHOLD", 0.5))
        self.batch_size = int(os.getenv("INFERENCE_BATCH_SIZE", 8))
        # top_k=None: retorna o score de todos os rótulos (toxic-bert é multi-label)
        # device=-1 (CPU): ver comentário em prompt_detection.py
        self.clf = pipeline("text-classification", model=model, top_k=None, truncation=True, device=-1)

    def toxic_language_detection_batch(self, input_texts:list=None):
        if not input_texts or not all(input_texts):
            raise ValueError(f"Sem texto para ser analisado na detecção de toxicidade!")
        try:
            results = []
            for out in self.clf(input_texts, batch_size=self.batch_size):
                scores = out if isinstance(out, list) else [out]  # versões do transformers diferem no formato
                flagged = [s for s in scores if s["score"] >= self.threshold]
                results.append({"passed": not flagged, "label": flagged[0]["label"] if flagged else None,
                                "score": max(s["score"] for s in scores)})
            return results
        except Exception as e:
            raise ValueError(f"Erro ao detectar toxicidade: {e}")

    def toxic_language_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado na detecção de toxicidade!")
        return self.toxic_language_detection_batch([input_text])[0]
