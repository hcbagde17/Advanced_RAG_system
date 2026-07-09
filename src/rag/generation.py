# generation.py - Build the LLM and generate grounded answers from context chunks.

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.rag.config import settings


SYSTEM_PROMPT = """\
You are an expert research assistant. Answer the user's question comprehensively and thoroughly using ONLY the \
context chunks provided below. If the answer is not contained in the context, say \
"I cannot answer this question from the provided documents."

Rules:
1. Provide a detailed, well-explained answer. Do not be overly brief.
2. Do NOT include inline citations like [Source: X, Page: Y] in your response. Just provide a natural, fluent answer based on the facts in the context.
3. Do NOT use any prior knowledge beyond what is in the context.
"""


def get_llm(provider=None, model=None):
    """Return a LangChain chat model. Defaults to Qwen via HuggingFace (set in config)."""
    p    = provider or settings.LLM_PROVIDER
    m    = model    or settings.LLM_MODEL
    temp = settings.LLM_TEMPERATURE

    if p == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        endpoint = HuggingFaceEndpoint(
            repo_id=m,
            huggingfacehub_api_token=settings.HUGGINGFACE_API_KEY,
            max_new_tokens=settings.LLM_MAX_TOKENS,
            temperature=temp,
        )
        # ChatHuggingFace wraps the endpoint so it accepts SystemMessage/HumanMessage
        return ChatHuggingFace(llm=endpoint)

    elif p == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=m, google_api_key=settings.GOOGLE_API_KEY, temperature=temp)

    else:
        raise ValueError(f"Unknown LLM provider: '{p}'. Choose 'huggingface', 'gemini'.")



def _build_context(chunks):
    """Format retrieved chunks into a numbered context block for the prompt."""
    parts = []
    for i, doc in enumerate(chunks, 1):
        m = doc.metadata
        header = (
            f"[Chunk {i}] "
            f"Source: {m.get('source', 'unknown')}, "
            f"Page {m.get('page', '?')}, "
            f"Section: {m.get('section', 'General')}"
        )
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def generate_answer(question, context_chunks, llm=None):
    """
    Generate an answer grounded in the given context chunks.
    Returns a dict with 'answer' (str) and 'sources' (list of dicts).
    """
    llm = llm or get_llm()
    context = _build_context(context_chunks)

    user_msg = (
        f"Context:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (cite sources inline):"
    )

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ])
    answer = response.content if hasattr(response, "content") else str(response)

    sources = [
        {
            "source":   doc.metadata.get("source", "unknown"),
            "page":     doc.metadata.get("page", "?"),
            "section":  doc.metadata.get("section", "General"),
            "chunk_id": doc.metadata.get("chunk_id", ""),
        }
        for doc in context_chunks
    ]

    return {"answer": answer, "sources": sources}
