import streamlit as st
import requests
import json
from neo4j import GraphDatabase

# ==========================================
# 1. Neo4j DB 연결 설정
# ==========================================
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")

@st.cache_resource
def init_connection():
    """DB 연결을 한 번만 수행하고 캐싱하여 속도를 높입니다."""
    driver = GraphDatabase.driver(URI, auth=AUTH)
    return driver

neo4j_driver = init_connection()

# ==========================================
# 2. 로컬 AI 엔진 연동 함수 (Ollama)
# ==========================================
def embed(text):
    """사용자의 질문을 벡터 숫자로 변환합니다."""
    res = requests.post(
        'http://localhost:11434/api/embeddings', 
        json={'model': 'nomic-embed-text', 'prompt': text}
    )
    return res.json()['embedding']

def chat_stream_with_ollama(messages):
    """Llama 3 모델에 질문을 보내고, 답변을 실시간(Stream)으로 받아옵니다."""
    res = requests.post(
        'http://localhost:11434/api/chat', 
        json={'model': 'llama3', 'messages': messages, 'stream': True},
        stream=True
    )
    
    # 생성되는 답변을 한 글자씩 실시간으로 화면에 전달(yield)합니다.
    for line in res.iter_lines():
        if line:
            decoded_line = line.decode('utf-8')
            data = json.loads(decoded_line)
            if "message" in data and "content" in data["message"]:
                yield data["message"]["content"]

# ==========================================
# 3. Streamlit 웹 사용자 인터페이스 (UI)
# ==========================================
st.set_page_config(page_title="나만의 로컬 RAG 비서", page_icon="🤖", layout="centered")
st.title("🤖 My Local RAG Chatbot")
st.markdown("Neo4j 지식 그래프와 Llama3가 결합된 100% 로컬 보안 챗봇입니다.")

# 대화 기록 저장소 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 기록을 화면에 다시 그려줍니다.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자가 입력창에 질문을 입력했을 때 실행되는 로직
if prompt := st.chat_input("문서 내용에 대해 물어보세요! (예: 리눅스 커널이 뭐야?)"):
    
    # 1) 사용자 질문 출력
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2) AI 답변 생성 및 출력
    with st.chat_message("assistant"):
        # 문서 검색
        q_emb = embed(prompt)
        records, _, _ = neo4j_driver.execute_query(
            """CALL db.index.vector.queryNodes('my_pdf_index', 3, $e)
               YIELD node, score RETURN node.text AS text, score""",
            e=q_emb
        )
        context_str = "\n".join([r['text'] for r in records])

        # 프롬프트 조합 (한국어 답변 지시)
        llm_messages = [
            {"role": "system", "content": "You are a helpful assistant. Use the provided context to answer the user's question accurately. Please answer in Korean (반드시 한국어로 답변해줄 것)."},
            {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {prompt}"}
        ]
        
        # 스트리밍 효과로 타다닥 화면에 글자 출력
        response_stream = chat_stream_with_ollama(llm_messages)
        full_response = st.write_stream(response_stream)
        
        # 참고 문서 출처 제공
        with st.expander("🔍 참고한 문서 출처 보기"):
            st.info(context_str)
            
    # 완성된 답변을 대화 기록에 저장
    st.session_state.messages.append({"role": "assistant", "content": full_response})