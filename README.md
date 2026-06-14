```markdown
# 🤖 100% Local Knowledge Graph RAG 챗봇 프로젝트

## 📝 프로젝트 개요
이 프로젝트는 외부 API 통신 없이 **100% 로컬 환경(내 PC)**에서 구동되는 보안 특화 RAG(Retrieval-Augmented Generation) 시스템입니다. 사용자의 PDF 문서를 분석하여 **Neo4j 그래프 데이터베이스**에 적재하고, **Ollama(Llama 3)**를 활용하여 할루시네이션 없는 정확한 한국어 답변을 제공합니다.

## 🛠 시스템 구성 및 기술 스택 (Tech Stack)
* **운영체제 / 인프라:** macOS (Apple Silicon), Docker Desktop
* **개발 환경:** Anaconda (Python 3.10), VS Code, Jupyter Notebook
* **Vector & Graph DB:** Neo4j (Docker Container)
* **Local LLM & Embedding:** Ollama (`llama3`, `nomic-embed-text`)
* **데이터 추출 (PDF):** `pdfplumber`
* **웹 프론트엔드 (UI):** Streamlit

---

## 🚀 Step-by-Step 설치 가이드

### Phase 1: 로컬 인프라 세팅 (DB & AI 엔진)

**1. Neo4j (그래프 데이터베이스) 실행**
Docker Desktop이 실행된 상태에서 터미널을 열고 아래 명령어로 DB를 구동합니다.
```bash
docker run -d --name neo4j-local-rag \
    -p 7474:7474 -p 7687:7687 \
    -v neo4j_local_data:/data \
    -v neo4j_local_logs:/logs \
    -e NEO4J_AUTH=neo4j/password \
    neo4j:latest

```

**2. Ollama 및 로컬 AI 모델 설치**

* [Ollama 공식 홈페이지](https://ollama.com/)에서 앱을 다운로드 및 설치 후 실행합니다.
* 터미널에서 아래 명령어로 모델을 다운로드합니다.

```bash
ollama pull llama3
ollama pull nomic-embed-text

```

---

### Phase 2: 파이썬 가상환경 및 필수 패키지 설치

macOS의 시스템 파이썬 보호(PEP 668) 충돌을 방지하기 위해 **VS Code 주피터 노트북** 내부에서 설치를 진행합니다.

**1. 아나콘다 가상환경 생성 (터미널)**

```bash
conda create -n local-rag python=3.10 -y
conda activate local-rag

```

**2. 패키지 설치 (VS Code 주피터 노트북 `main.ipynb` 생성 후 실행)**
우측 상단 커널을 `local-rag`로 맞춘 후, 아래 코드를 셀에서 실행합니다.

```python
import sys
import subprocess

subprocess.check_call([
    sys.executable, '-m', 'pip', 'install', 
    'neo4j', 'pdfplumber', 'requests', 'jupyter', 'streamlit', '--break-system-packages'
])
print("✅ 모든 필수 라이브러리 설치 완료!")

```

---

## 🏃‍♂️ 실행 가이드

### Step 1: PDF 데이터 적재 (Data Ingestion)

1. 프로젝트 폴더 최상단에 분석할 PDF 파일을 `my_document.pdf` 이름으로 넣습니다.
2. `main.ipynb` 셀에 아래 코드를 넣고 실행하여 Neo4j에 데이터를 적재합니다.

```python
import pdfplumber
import requests
from neo4j import GraphDatabase

# 1. 환경 설정 및 DB 연결
URI = "bolt://localhost:7687"
AUTH = ("neo4j", "password")
neo4j_driver = GraphDatabase.driver(URI, auth=AUTH)

# 2. 임베딩 함수
def embed(texts):
    embeddings = []
    for text in texts:
        res = requests.post('http://localhost:11434/api/embeddings', json={'model': 'nomic-embed-text', 'prompt': text})
        embeddings.append(res.json()['embedding'])
    return embeddings

# 3. PDF 추출 및 청킹 (Chunking)
full_text = ""
with pdfplumber.open("my_document.pdf") as pdf:
    for page in pdf.pages:
        if extracted := page.extract_text():
            full_text += extracted + "\n"

words = full_text.split()
pdf_chunks = [" ".join(words[i:i + 100]) for i in range(0, len(words), 80)]
pdf_embeddings = embed(pdf_chunks)

# 4. Neo4j 지식 그래프 적재
cypher_query = """
MERGE (doc:Document {title: 'my_document'})
WITH doc, $chunks AS chunks, $embeddings AS embs, range(0, size($chunks)-1) AS idx
UNWIND idx AS i
MERGE (c:Chunk {id: 'my_document_chunk_' + toString(i)})
SET c.text = chunks[i]
MERGE (doc)-[:HAS_CHUNK]->(c)
WITH c, embs[i] AS e
CALL db.create.setNodeVectorProperty(c, 'embedding', e)
"""
neo4j_driver.execute_query(cypher_query, chunks=pdf_chunks, embeddings=pdf_embeddings)
print("🎉 PDF 데이터 Neo4j 적재 완료!")

```

### Step 2: 웹 챗봇 UI 실행 (Streamlit)

프로젝트 폴더에 `app.py`를 생성하고, 이전 단계에서 작성한 **Streamlit UI 전체 코드**를 저장합니다.

이후 VS Code 하단 터미널을 열고 아래 명령어를 통해 웹 서버를 구동합니다. (반드시 올바른 파이썬 경로를 사용합니다.)

```bash
/opt/homebrew/anaconda3/envs/local-rag/bin/python -m streamlit run app.py

```

> 브라우저 팝업과 함께 나만의 로컬 RAG 챗봇 화면이 시작됩니다!

```

```