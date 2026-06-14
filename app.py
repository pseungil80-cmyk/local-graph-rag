import streamlit as st
import requests
from neo4j import GraphDatabase

# ---------------------------------------------------------
# 1. DB 연결 및 벡터 인덱스 셋업
# ---------------------------------------------------------
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")

@st.cache_resource
def init_connection():
    driver = GraphDatabase.driver(URI, auth=AUTH)
    # 방금 넣은 Chunk 노드들을 검색할 수 있도록 벡터 인덱스를 생성합니다.
    driver.execute_query(
        """CREATE VECTOR INDEX my_pdf_index IF NOT EXISTS
           FOR (c:Chunk) ON c.embedding
           OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}"""
    )
    return driver

neo4j_driver = init_connection()

# ---------------------------------------------------------
# 2. 로컬 AI 함수 (임베딩 & 챗봇)
# ---------------------------------------------------------
def embed(text):
    res = requests.post('http://localhost:11434/api/embeddings', json={'model': 'nomic-embed-text', 'prompt': text})
    return res.json()['embedding']

def chat_with_ollama(messages):
    res = requests.post('http://localhost:11434/api/chat', json={'model': 'llama3', 'messages': messages, 'stream': False})
    return res.json()['message']['content']

# ---------------------------------------------------------
# 3. Streamlit 웹 화면 UI 구성
# ---------------------------------------------------------
st.set_page_config(page_title="나만의 로컬 RAG 비서", page_icon="🤖")
st.title("🤖 My Local RAG Chatbot")
st.markdown("Neo4j와 Llama3가 결합된 100% 로컬 보안 챗봇입니다. 내 PDF 문서에 대해 물어보세요!")

# 채팅 기록을 저장하는 공간 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 채팅 기록 화면에 표시
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자가 질문을 입력했을 때의 동작
if prompt := st.chat_input("문서 내용에 대해 물어보세요! (예: 이 규정집의 핵심 내용은 뭐야?)"):
    # 사용자 질문 화면에 출력
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # AI 답변 생성 과정
    with st.chat_message("assistant"):
        with st.spinner("문서를 검색하고 답변을 생각하는 중입니다..."):
            
            # 1) 질문을 벡터로 변환
            q_emb = embed(prompt)

            # 2) Neo4j DB에서 질문과 유사한 조각(Chunk) 3개 검색
            records, _, _ = neo4j_driver.execute_query(
                """CALL db.index.vector.queryNodes('my_pdf_index', 3, $e)
                   YIELD node, score RETURN node.text AS text, score""",
                e=q_emb
            )
            retrieved_docs = [r['text'] for r in records]
            context_str = "\n".join(retrieved_docs)

            # 3) Llama3에 전달할 프롬프트 조합 (한국어 답변 지시)
            llm_messages = [
                {"role": "system", "content": "You are a helpful assistant. Use the provided context to answer the user's question. Please answer in Korean (한국어로 답변해줘)."},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {prompt}"}
            ]
            
            # 4) 답변 생성 및 출력
            answer = chat_with_ollama(llm_messages)
            st.markdown(answer)
            
            # 5) 답변의 근거(출처)를 접었다 펼칠 수 있게 제공
            with st.expander("🔍 참고한 문서 출처 보기"):
                st.write(context_str)
            
    st.session_state.messages.append({"role": "assistant", "content": answer})