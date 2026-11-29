import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import uvicorn
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from anon_lib import Anonymizer

from graph import build_graph

load_dotenv()

CHECKS = ("prompt_injection", "jailbreak", "toxic")
# Texto grande vira milhares de chunks x 3 modelos em CPU; limita o custo de uma requisição
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", 20000))

class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    # Opcionais: agrupam/atribuem o trace no Langfuse (ignorados com o tracing desligado)
    user_id: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    # Devolve `masked_text` (PII trocada por tags como [CPF_0], [EMAIL_0]). O Langfuse é sempre mascarado, com ou sem isto
    mask_pii: bool = False
    # Para no primeiro lote de chunks reprovado: quando só importa saber se o texto é seguro
    stop_on_first_flag: bool = False


_anon = Anonymizer(language=os.getenv("PII_LANGUAGE", "pt-br"))

def mask_trace_data(data):
    """Máscara do Langfuse: anonimiza todo texto que vai para `input`/`output` dos traces e spans.

    O SDK a chama com `data=` e, se ela levantar erro, troca o conteúdo por "<fully masked ...>"
    (falha fechada). Ela cobre `input` e `output`, mas não `metadata`: nada com texto do usuário deve ir lá.
    """
    if isinstance(data, str):
        return _anon.anonimize_text(data)[0] if data.strip() else data
    if isinstance(data, dict):
        return {k: mask_trace_data(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [mask_trace_data(v) for v in data]
    return data


def make_langfuse():
    # Langfuse só liga se as chaves existirem; lê LANGFUSE_HOST/PUBLIC_KEY/SECRET_KEY do ambiente
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import Langfuse  # langfuse==2.x
    return Langfuse(mask=mask_trace_data)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = build_graph()
    app.state.langfuse = make_langfuse()
    yield
    if app.state.langfuse:
        app.state.langfuse.flush()


app = FastAPI(title="Protection4All", lifespan=lifespan)

@app.get("/health")
async def request_health():
    return {"response": "API is online!"}

@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text vazio")
    # getattr: sem o lifespan (TestClient sem `with`) o atributo não existe
    lf = getattr(app.state, "langfuse", None)
    # O texto bruto só entra no cliente do Langfuse; a máscara dele (mask_trace_data) o anonimiza antes do envio
    trace = lf.trace(name="analyze", user_id=req.user_id, session_id=req.session_id,
                     input={"text": req.text}) if lf else None
    config = {"callbacks": [trace.get_langchain_handler()]} if trace else {}
    state = await run_in_threadpool(
        app.state.graph.invoke,
        {"input_text": req.text, "stop_on_first_flag": req.stop_on_first_flag, "mask_pii": req.mask_pii}, config)
    rows = state["rows"]
    result = {"safe": state["safe"], "chunks": rows, "analyzed_chunks": len(rows),
              "total_chunks": state["total_chunks"], "trace_id": trace.id if trace else None}
    if req.mask_pii:
        result["masked_text"] = state["masked_text"]
    if trace:
        trace.update(output={"safe": result["safe"], "chunks": rows})
        # Scores filtráveis no Langfuse: veredito geral, maior score de cada detector entre os chunks e se há PII
        trace.score(name="safe", value=float(state["safe"]))
        for name in CHECKS:
            trace.score(name=f"{name}_score", value=max(r["scores"][name] for r in rows))
        trace.score(name="pii_found", value=float(any(r["pii"] for r in rows)))
    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT_API_SERVICE", 8075)))
