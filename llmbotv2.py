#llmbotv2

import re
import os
import time
import fitz
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from collections import deque
import ollama

# === PDF 로드 ===
file_path = os.getenv("RAG_SOURCE_PDF", "llmbot/건설업 사고사망 핵심위험요인 평가표.pdf")
model = "exaone3.5:2.4b"
chroma_path = "./chroma_db"
collection_name = "rag_collection"

def load_pdf_by_page(file_path):
    print("📄 PDF 파일 로드 중...")
    start_time = time.time()
    doc = fitz.open(file_path)
    pages = [page.get_text("text") for page in doc]
    doc.close()
    print(f"✅ 로딩 완료 (페이지 수: {len(pages)}) ⏱️ {time.time() - start_time:.2f}초")
    return pages

def split_text_with_pages(pages):
    chunks, metadatas = [], []
    for i, text in enumerate(pages):
        page_num = i + 1
        if text.strip():
            chunks.append(text.strip())
            metadatas.append({"page": page_num, "text": text.strip()})
    return chunks, metadatas

def embed_chunks(chunks, metadatas, embedder, collection):
    print("🔎 텍스트 임베딩 중...")
    embeddings = embedder.encode(chunks, convert_to_tensor=False)
    for i, (chunk, embedding, metadata) in enumerate(zip(chunks, embeddings, metadatas)):
        collection.add(
            ids=[f"chunk_{i + 1}"],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
        )
    print("✅ 임베딩 완료!")
def ensure_pdf_is_embedded():
    count = collection.count()
    if count > 0:
        print(f"✅ 이미 {count}개의 벡터가 존재합니다. 재임베딩 생략.")
        return
    print("⚠️ 벡터 데이터가 없습니다. PDF 임베딩을 시작합니다.")
    pages = load_pdf_by_page(file_path)
    chunks, metadatas = split_text_with_pages(pages)
    embed_chunks(chunks, metadatas, embedder, collection)

# === 메시지 관리자 ===
class Message_manager:
    def __init__(self):
        self._system_msg = {"role": "system", "content": ""}
        self.queue = deque(maxlen=10)

    def create_msg(self, role, content):
        return {"role": role, "content": content}

    def system_msg(self, content):
        self._system_msg = self.create_msg("system", content)

    def append_msg(self, content):
        self.queue.append(self.create_msg("user", content))

    def append_msg_by_assistant(self, content):
        self.queue.append(self.create_msg("assistant", content))

    def generate_prompt(self, retrieved_docs):
        # 문서에 해당 내용 없으면 친절히 설명하되 문서 기반 아님을 알리도록 유도
        if len(retrieved_docs) == 1 and "문서에 해당 내용이 없습니다" in retrieved_docs[0]:
            return [
                self._system_msg,
                {
                    "role": "system",
                    "content": (
                        "문서 내용에 없는데 설명해드릴게요. "
                        "다만 사전 지식이나 추측이 아닌 일반적인 상식 수준에서 답변하고, "
                        "문서 기반 답변이 아님을 명확히 알리세요."
                    )
                },
            ] + list(self.queue)

        docs = "\n".join(retrieved_docs)
        return [
            self._system_msg,
            {
                "role": "system",
                "content": f"문서 내용: {docs}\n질문에 대한 답변은 문서 내용을 기반으로 정확히 제공하시오.",
            },
        ] + list(self.queue)

msgManager = Message_manager()
msgManager.system_msg(
    "가장 마지막 'user'의 'content'에 대해 답변한다. "
    "질문에 답할 때는 'system' 메시지 중 '문서 내용'에 명시된 부분을 우선 참고하여 정확히 답한다. "
    "답변에는 관련된 문서의 '출처 페이지 번호'를 함께 명시해야 해. (예: '출처: 3페이지') "
    "문서에 내용이 없으면 '문서 내용에 없는데 설명해드릴게요.'라고 시작하고, "
    "그 이후 일반적인 상식 수준에서 답변하되, 문서 기반 답변이 아님을 명확히 알려야 해. "
    "사전 지식이나 추측은 절대 금지야. "
    "작업이 있다고 하면 재해유발요인이 될 만한 기인물을 물어보도록 해. "
    "기인물을 알려주면 그에 따른 위험성 감소대책을 말해줘."
)

# === 검색 함수 ===
def retrieve_docs(query, collection, embedder, top_k=2):
    query_embedding = embedder.encode(query, convert_to_tensor=False)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    if not results["metadatas"] or not results["metadatas"][0]:
        return ["문서에 해당 내용이 없습니다. 관리자에게 문의 바랍니다."]

    return [
        doc["text"] + f"\n(출처: {doc.get('page', '?')}페이지)"
        for doc in results["metadatas"][0]
    ]

# === LLM 응답 생성 ===
def generate_answer(query, retrieved_docs):
    msgManager.append_msg(query)
    prompt = msgManager.generate_prompt(retrieved_docs)

    print("💬 답변: ", end="", flush=True)
    full_answer = ""
    for response in ollama.chat(model=model, messages=prompt, stream=True):
        chunk = response["message"]["content"]
        print(chunk, end="", flush=True)
        full_answer += chunk
    print()
    return full_answer

# === 외부에서 import 가능한 객체 ===
embedder = SentenceTransformer("intfloat/multilingual-e5-small")
client = chromadb.PersistentClient(path=chroma_path)
collection = client.get_or_create_collection(collection_name)

# === 처음 실행 시에만 임베딩 ===
def ensure_pdf_is_embedded():
    count = collection.count()
    if count > 0:
        print(f"✅ 이미 {count}개의 벡터가 존재합니다. 재임베딩 생략.")
        return
    print("⚠️ 벡터 데이터가 없습니다. PDF 임베딩을 시작합니다.")
    pages = load_pdf_by_page(file_path)
    chunks, metadatas = split_text_with_pages(pages)
    embed_chunks(chunks, metadatas, embedder, collection)

# === 실행용 챗루프 (선택)
def chat_loop():
    pages = load_pdf_by_page(file_path)
    chunks, metadatas = split_text_with_pages(pages)
    while True:
        query = input("> ")
        if query.lower() == "exit":
            break
        docs = retrieve_docs(query, collection, embedder)
        answer = generate_answer(query, docs)
        msgManager.append_msg_by_assistant(answer)

# === 메인 진입점 ===
if __name__ == "__main__":
    ensure_pdf_is_embedded()
    chat_loop()

"""

# === 페이지 질문 여부 판단 ===
def is_page_query(query):
    match = re.search(r"(\d+)\s*페이지", query)
    return int(match.group(1)) if match else None

# === 챗봇 루프 ===
def chat_loop(pages, metadatas, collection, embedder):
    print("\n🤖 RAG 챗봇 시작! 질문 입력 (종료하려면 'exit'):")
    while True:
        query = input("> ")
        if query.lower() == "exit":
            print("👋 챗봇 종료!")
            break

        page_num = is_page_query(query)
        if page_num:
            if 1 <= page_num <= len(pages):
                print(f"\n📄 {page_num}페이지 내용:")
                print("-" * 40)
                print(pages[page_num - 1].strip() or "[내용 없음]")
            else:
                print("⚠️ 해당 페이지는 문서에 없습니다.")
            continue

        docs = retrieve_docs(query, collection, embedder)
        answer = generate_answer(query, docs)
        msgManager.append_msg_by_assistant(answer)

# === 실행 ===
if __name__ == "__main__":
    embedder = SentenceTransformer("intfloat/multilingual-e5-small")

    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("rag_collection")

    pages = load_pdf_by_page(file_path)
    chunks, metadatas = split_text_with_pages(pages)
    embed_chunks(chunks, metadatas, embedder, collection)

    chat_loop(pages, metadatas, collection, embedder)
"""