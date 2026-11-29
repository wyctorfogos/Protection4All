from langgraph.graph import StateGraph, START, END
from models.schemas import *
from models.toxic_language import ToxicLanguageDetection
from models.prompt_detection import PromptInjectionDetection
from models.jailbreak_detector import JailBreakDetection
from utils import split_sentences


# Instanciar os modelos
model_toxic_language = ToxicLanguageDetection()
model_promptinjection = PromptInjectionDetection()
mode_jailbreak= JailBreakDetection()

# Fluxo do diagrama: User -> Break sentences -> (Prompt-Injection | Jailbreak | Toxic) -> Joint results -> End
# Definição dos nodes
def break_sentences(state: AnalyzedText):
    if not state["input_text"]:
        raise ValueError("Sem texto de entrada!")
    return {"chunck_text_list": split_sentences(entry_text=state["input_text"])}

def make_detector(name:str, fn):
    # Cada node grava a sua chave: uma lista por chunk com o veredito e o score
    def detector(state: AnalyzedText):
        outs = [fn(input_text=c) for c in state["chunck_text_list"]]
        return {name: [{"flagged": not o["passed"], "score": o["score"]} for o in outs]}
    return detector

def joint_results(state:AnalyzedText):
    """
        Juntar os resultados das inferências

    Args:
        state (AnalyzedText): Estados dos processos
    """
    names = ["prompt_injection", "jailbreak", "toxic"]
    rows = [
        {"text": c,
         **{n: state[n][i]["flagged"] for n in names},
         "scores": {n: state[n][i]["score"] for n in names}}
        for i, c in enumerate(state["chunck_text_list"])
    ]
    return {"rows": rows, "safe": not any(r[n] for r in rows for n in names)}

def build_graph():
    checks = {
        "prompt_injection": model_promptinjection.prompt_detection,
        "jailbreak": mode_jailbreak.jailbreak_detection,
        "toxic": model_toxic_language.toxic_language_detection,
    }
    g = StateGraph(AnalyzedText)
    g.add_node("break_sentences", break_sentences)
    for name, fn in checks.items():
        # Node com sufixo: o LangGraph não aceita o mesmo nome de node e de chave de estado
        g.add_node(f"{name}_node", make_detector(name, fn))
    g.add_node("joint_results", joint_results)

    g.add_edge(START, "break_sentences")
    for name in checks:
        g.add_edge("break_sentences", f"{name}_node")
        g.add_edge(f"{name}_node", "joint_results")
    g.add_edge("joint_results", END)
    return g.compile()

