import ollama

from local_rag.config import OLLAMA_HOST, OLLAMA_MODEL, TEMPERATURE


def stream_answer(prompt):
    """Stream an answer from Ollama, yielding text chunks."""
    client = ollama.Client(host=OLLAMA_HOST)
    for chunk in client.generate(model=OLLAMA_MODEL, 
                                prompt= prompt, 
                                options={"temperature": TEMPERATURE},
                                stream=True):
        yield chunk["response"]