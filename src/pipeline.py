from concurrent.futures import ThreadPoolExecutor

from models import PromptInjectionDetection, JailBreakDetection, ToxicLanguageDetection
from utils import split_sentences

def build_checks():
    # Instancia os detectores uma vez (carregam modelos ao criar)
    return {
        "prompt_injection": PromptInjectionDetection().prompt_detection,
        "jailbreak": JailBreakDetection().jailbreak_detection,
        "toxic": ToxicLanguageDetection().toxic_language_detection,
    }

def analyze_text(text:str=None, checks:dict=None):
    # Fluxo do diagrama: quebra em sentenças -> 3 detectores em paralelo -> resultado conjunto
    chunks = split_sentences(entry_text=text)
    with ThreadPoolExecutor() as pool:
        futures = [
            {name: pool.submit(fn, chunk) for name, fn in checks.items()}
            for chunk in chunks
        ]
        rows = [
            {"text": chunk, **{name: f.result()["passed"] for name, f in row.items()}}
            for chunk, row in zip(chunks, futures)
        ]
    # passed=True significa sem problema detectado
    return {
        "safe": all(all(r[name] for name in checks) for r in rows),
        "chunks": rows,
    }
