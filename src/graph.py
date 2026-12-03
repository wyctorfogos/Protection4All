import os

from anon_lib import Anonymizer
from langgraph.graph import StateGraph, START, END
from models.schemas import *
from models import *
from utils import split_sentences

# Nomes dos detectores: api.py e eval.py usam esta lista
CHECKS = ("prompt_injection", "jailbreak", "toxic", "moderation")

# Fluxo do diagrama: User -> Break sentences -> (Prompt-Injection | Jailbreak | Toxic) -> Joint results -> Anonymize -> End
def break_sentences(state: AnalyzedText):
    if not state["input_text"]:
        raise ValueError("Sem texto de entrada!")
    return {"chunck_text_list": split_sentences(entry_text=state["input_text"])}

def make_detector(name:str, fn, window:int=8):
    def detector(state: AnalyzedText):
        chunks = state["chunck_text_list"]
        if not state.get("stop_on_first_flag"):
            outs = fn(chunks)
        else:
            outs = []
            for i in range(0, len(chunks), window):
                batch = fn(chunks[i:i + window])
                outs += batch
                if any(not o["passed"] for o in batch):
                    break
        return {name: [{"flagged": not o["passed"], "score": o["score"],
                        **({"categories": o["categories"]} if "categories" in o else {})} for o in outs]}
    return detector

def joint_results(state:AnalyzedText):
    """
        Juntar os resultados das inferências

    Args:
        state (AnalyzedText): Estados dos processos
    """
    names = CHECKS
    chunks = state["chunck_text_list"]
    # Sem stop_on_first_flag todos têm o tamanho de `chunks`; com stop_on_first_flag vale o trecho que todos analisaram,
    # e o detector mais curto parou justamente por ter achado um problema, então `safe` fica False.
    n_done = min(len(state[n]) for n in names)
    rows = [
        {"text": c,
         **{n: state[n][i]["flagged"] for n in names},
         "scores": {n: state[n][i]["score"] for n in names},
         "categories": {n: state[n][i]["categories"] for n in names if "categories" in state[n][i]}}
        for i, c in enumerate(chunks[:n_done])
    ]
    return {"rows": rows, "safe": not any(r[n] for r in rows for n in names), "total_chunks": len(chunks)}

def make_anonymize_node(anon: Anonymizer):
    # Roda depois do joint_results. Detecta e mascara PII com a anon-lib (regex, sem rede nem LLM).
    # PII não reprova o texto (não entra em `safe`): cada linha ganha `pii` (tipos achados) e,
    # só com mask_pii, `masked_text`; o texto inteiro mascarado vai em `masked_text` do estado.
    def mask(text: str):
        if not text.strip():  # a lib levanta ValueError com texto vazio
            return text, []
        masked, tags = anon.anonimize_text(text)
        return masked, sorted({tag[1:tag.rindex("_")] for tag in tags})  # "[CPF_0]" -> "CPF"

    def anonymize_node(state: AnalyzedText):
        want_mask = state.get("mask_pii", False)
        rows = []
        for row in state["rows"]:
            masked, types = mask(row["text"])
            rows.append({**row, "pii": types, **({"masked_text": masked} if want_mask else {})})
        out = {"rows": rows}
        if want_mask:
            # Texto inteiro e não a junção dos chunks: eles se sobrepõem (chunk_overlap) e duplicariam trechos
            out["masked_text"] = mask(state["input_text"])[0]
        return out
    return anonymize_node

def build_graph():
    window = int(os.getenv("INFERENCE_BATCH_SIZE", 8))
    # Os modelos carregam aqui (e não no import), assim importar o módulo é barato
    checks = {
        "prompt_injection": PromptInjectionDetection().prompt_detection_batch,
        "jailbreak": JailBreakDetection().jailbreak_detection_batch,
        "toxic": ToxicLanguageDetection().toxic_language_detection_batch,
        "moderation": ModerationDetection().moderation_detection_batch,
    }
    g = StateGraph(AnalyzedText)
    g.add_node("break_sentences", break_sentences)
    for name, fn in checks.items():
        # Node com sufixo: o LangGraph não aceita o mesmo nome de node e de chave de estado
        g.add_node(f"{name}_node", make_detector(name, fn, window))
    g.add_node("joint_results", joint_results)
    g.add_node("anonymize_node", make_anonymize_node(Anonymizer(language=os.getenv("PII_LANGUAGE", "pt-br"))))

    g.add_edge(START, "break_sentences")
    for name in checks:
        g.add_edge("break_sentences", f"{name}_node")
        g.add_edge(f"{name}_node", "joint_results")
    g.add_edge("joint_results", "anonymize_node")
    g.add_edge("anonymize_node", END)
    return g.compile()

