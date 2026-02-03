# llm_utils.py
from llmbotv2 import retrieve_docs, generate_answer

def get_llm_safety_tip(query, collection, embedder):
    retrieved_docs = retrieve_docs(query, collection, embedder)
    answer = generate_answer(query, retrieved_docs)
    return answer
