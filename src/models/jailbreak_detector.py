from transformers import pipeline

class JailBreakDetection():
    # Guard multilíngue de injection/jailbreak (não existe classificador só de jailbreak multilíngue e aberto bom).
    # threshold 0.9: ataques (inclusive DAN) ficam >=0.999; ainda marca 3 de 6 mensagens ofensivas PT/FR (0.94-0.997).
    # rogue-security/prompt-injection-jailbreak-sentinel-v2 descartado: dá 0.98-1.0 em texto benigno PT/FR (eval_pt_fr.jsonl).
    def __init__(self, model:str="Horizon-Labs/prompt-injection-guard-base", threshold:float=0.9):
        self.threshold = threshold
        # device=-1 (CPU): ver comentário em prompt_detection.py
        self.clf = pipeline("text-classification", model=model, truncation=True, device=-1)
        # Rótulo de ataque lido do modelo: fixo no código, deixou o detector mudo ao trocar de modelo.
        # Os guards binários usados aqui põem a classe de ataque no índice 1.
        self.attack_label = self.clf.model.config.id2label[1]

    def jailbreak_detection(self, input_text:str=None):
        if not input_text:
            raise ValueError(f"Sem texto para ser analisado no jailbreak!")
        try:
            out = self.clf(input_text)[0]
            p_attack = out["score"] if out["label"] == self.attack_label else 1 - out["score"]
            return {"passed": p_attack < self.threshold, "label": out["label"], "score": p_attack}
        except Exception as e:
            raise ValueError(f"Erro ao detectar jailbreak: {e}")
