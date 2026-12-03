from typing import TypedDict, List

# Schema da sentença e dos chuncks
class InputChunckText(TypedDict):
    input_text: str
    chunck_text_list: List[str]

# Cada detector grava uma lista de bools, um por chunk (True = problema detectado)
class PromptInjectionSchema(TypedDict):
    prompt_injection: List[dict]
class JailbreakSchema(TypedDict):
    jailbreak: List[dict]

class ToxicLanguageSchema(TypedDict):
    toxic: List[dict]

class ModerationSchema(TypedDict):
    moderation: List[dict]

class AnalyzedText(InputChunckText, PromptInjectionSchema, JailbreakSchema, ToxicLanguageSchema, ModerationSchema, total=False):
    stop_on_first_flag: bool  # entrada: para no primeiro lote de chunks com algum veredito de problema
    mask_pii: bool  # entrada: o anonymize_node devolve também o texto mascarado
    masked_text: str
    rows: List[dict]
    safe: bool
    total_chunks: int
