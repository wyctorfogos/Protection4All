from transformers import pipeline

class ToxicLanguageDetection():
    def __init__(self, model:str="Horizon-Labs/multilingual-toxicity-base", threshold:float=0.5):
        self.threshold = threshold
        # top_k=None: retorna o score de todos os rótulos (toxic-bert é multi-label)
        # device=-1 (CPU): ver comentário em prompt_detection.py
        self.clf = pipeline("text-classification", model=model, top_k=None, truncation=True, device=-1)

    def toxic_language_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado na detecção de toxicidade!")
        try:
            out = self.clf(input_text)
            scores = out[0] if isinstance(out[0], list) else out  # versões do transformers diferem no formato
            flagged = [s for s in scores if s["score"] >= self.threshold]
            return {"passed": not flagged, "label": flagged[0]["label"] if flagged else None,
                    "score": max(s["score"] for s in scores)}
        except Exception as e:
            raise ValueError(f"Erro ao detectar toxicidade: {e}")
