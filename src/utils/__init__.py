import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

def read_data(data_file:str=None):
    try:
        # O arquivo NÃO é JSON válido: cada texto vem em "teste": """...""" (aspas triplas, quebras de linha cruas).
        # Extraímos os blocos direto, assim dá para colar texto sem escapar nada.
        # shortcut: um texto contendo """ quebra a extração, escapar ou trocar o formato se isso acontecer.
        with open(data_file, mode="r", encoding="utf-8") as file:
            texts = re.findall(r'"teste"\s*:\s*"""(.*?)"""', file.read(), flags=re.DOTALL)
        if not texts:
            raise ValueError('nenhum bloco "teste": """...""" encontrado')
        return [{"teste": t.strip()} for t in texts]
    except Exception as e:
        raise ValueError(f"Erro ao ler o arquivo de teste: {e}")

def split_sentences(
        entry_text:str=None,
        chunk_size:int=512,
        chunk_overlap:int=50
    ):
    try:
        if not entry_text:
            raise ValueError(f"Sem texto de entrada!")
        # Chuncking
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        
        chunks = splitter.split_text(entry_text)
        return chunks
    except Exception as e:
        raise ValueError(f"Erro ao realizar separar as sentenças: {e}")