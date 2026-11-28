from langgraph.graph import StateGraph, START, END
from models.schemas import *
from models.toxic_language import ToxicLanguageDetection
from models.prompt_detection import PromptInjectionDetection
from models.jailbreak_detector import JailBreakDetection
from pipeline import build_checks
from utils import split_sentences


# Instanciar os modelos
model_toxic_language = ToxicLanguageDetection()
model_promptinjection = PromptInjectionDetection()
mode_jailbreak= JailBreakDetection()

# Fluxo do diagrama: User -> Break sentences -> (Prompt-Injection | Jailbreak | Toxic) -> Joint results -> End
# Definição dos nodes
def break_sentences(state: InputChunckText):
    try:
        # Verificar se há texto de entrada
        if not state["input_text"]:
            raise ValueError("Sem texto de entrada!")
        result = split_sentences(entry_text=state["input_text"])
        state["chunck_text_list"] = result

    except Exception as e:
        raise ValueError(f"Erro ao processar o texto de entrada: {e}")

# 
def break_sentences(state:AnalyzedText):
    return {"chunks": split_sentences(entry_text=state["text"])}

def make_detector(state: AnalyzedText):    
    for c in state["chunck_text_list"]:
        state[""]["prompt_injection"] = model_promptinjection.prompt_detection(input_text=c)
        state["jailbreak"] = mode_jailbreak.jailbreak_detection(input_text=c)
        state["toxic"] = model_toxic_language.toxic_language_detection(input_text=c)
        

def joint_results(state:AnalyzedText):
    """ 
        Juntar os resultados das inferências

    Args:
        state (AnalyzedText): Estados dos processos
    """

def build_graph(checks:dict=None):
    
    g = StateGraph(AnalyzedText)
    g.add_node("break_sentences", break_sentences)
    for name, fn in checks.items():
        g.add_node(name, make_detector(name, fn))
    g.add_node("joint_results", joint_results)

    g.add_edge(START, "break_sentences")
    for name in checks:
        g.add_edge("break_sentences", name)
        g.add_edge(name, "joint_results")
    g.add_edge("joint_results", END)
    return g.compile()

