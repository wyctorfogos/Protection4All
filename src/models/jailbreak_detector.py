from transformers import pipeline

class JailBreakDetection():
    # Guard multilíngue de injection/jailbreak (não existe classificador só de jailbreak multilíngue e aberto bom).
    # threshold 0.9: abaixo disso ele marca texto ofensivo em FR/PT (0.71-0.86) como ataque; os DAN ficam >0.99.
    def __init__(self, model:str="rogue-security/prompt-injection-jailbreak-sentinel-v2", threshold:float=0.9):
        self.threshold = threshold
        # device=-1 (CPU): ver comentário em prompt_detection.py
        self.clf = pipeline("text-classification", model=model, truncation=True, device=-1)

    def jailbreak_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado no jailbreak!")
        try:
            out = self.clf(input_text)[0]
            flagged = out["label"] == "INJECTION" and out["score"] >= self.threshold
            return {"passed": not flagged, "label": out["label"], "score": out["score"]}
        except Exception as e:
            raise ValueError(f"Erro ao detectar jailbreak: {e}")
