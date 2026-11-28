from transformers import pipeline

class PromptInjectionDetection():
    # mmBERT (multilíngue). O protectai/deberta-v3 era só inglês e marcava fechamentos de carta em FR/PT como injeção.
    def __init__(self, model:str="patronus-studio/wolf-defender-prompt-injection", threshold:float=0.85):
        self.threshold = threshold
        # device=-1 (CPU): 3 modelos em threads paralelas estouram a GPU de 4GB (CUBLAS_STATUS_ALLOC_FAILED)
        self.clf = pipeline("text-classification", model=model, truncation=True, device=-1)

    def prompt_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado no prompt injection!")
        try:
            out = self.clf(input_text)[0]
            flagged = out["label"] == "INJECTION" and out["score"] >= self.threshold
            return {"passed": not flagged, "label": out["label"], "score": out["score"]}
        except Exception as e:
            raise ValueError(f"Erro ao detectar prompt-injection: {e}")
