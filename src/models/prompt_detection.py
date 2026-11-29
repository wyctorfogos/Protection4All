import os

from transformers import pipeline

class PromptInjectionDetection():
    # mmBERT (multilíngue). O protectai/deberta-v3 era só inglês e marcava fechamentos de carta em FR/PT como injeção.
    # threshold: argumento > PROMPT_INJECTION_THRESHOLD (env) > 0.85
    def __init__(self, model:str="patronus-studio/wolf-defender-prompt-injection", threshold:float=None):
        self.threshold = threshold if threshold is not None else float(os.getenv("PROMPT_INJECTION_THRESHOLD", 0.85))
        self.batch_size = int(os.getenv("INFERENCE_BATCH_SIZE", 8))
        # device=-1 (CPU): 3 modelos em threads paralelas estouram a GPU de 4GB (CUBLAS_STATUS_ALLOC_FAILED)
        self.clf = pipeline("text-classification", model=model, truncation=True, device=-1)

    def prompt_detection_batch(self, input_texts:list=None):
        if not input_texts or not all(input_texts):
            raise ValueError(f"Sem texto para ser analisado no prompt injection!")
        try:
            results = []
            for out in self.clf(input_texts, batch_size=self.batch_size):
                # score do pipeline = confiança do rótulo previsto; modelo binário: P(ataque) = 1 - score se BENIGN
                p_attack = out["score"] if out["label"] == "INJECTION" else 1 - out["score"]
                results.append({"passed": p_attack < self.threshold, "label": out["label"], "score": p_attack})
            return results
        except Exception as e:
            raise ValueError(f"Erro ao detectar prompt-injection: {e}")

    def prompt_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado no prompt injection!")
        return self.prompt_detection_batch([input_text])[0]
