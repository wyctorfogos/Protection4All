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
            # score do pipeline = confiança do rótulo previsto; modelo binário: P(ataque) = 1 - score se BENIGN
            p_attack = out["score"] if out["label"] == "INJECTION" else 1 - out["score"]
            return {"passed": p_attack < self.threshold, "label": out["label"], "score": p_attack}
        except Exception as e:
            raise ValueError(f"Erro ao detectar prompt-injection: {e}")
