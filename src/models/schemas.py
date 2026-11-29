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

class AnalyzedText(InputChunckText, PromptInjectionSchema, JailbreakSchema, ToxicLanguageSchema, total=False):
    rows: List[dict]
    safe: bool
