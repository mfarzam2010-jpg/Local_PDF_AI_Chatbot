from pathlib import Path
import hashlib, re, requests
import streamlit as st
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR=Path(__file__).parent/"pdf_qa_data"
UPLOAD_DIR=APP_DIR/"uploads"
CHROMA_DIR=APP_DIR/"chroma_db"
for folder in (APP_DIR,UPLOAD_DIR,CHROMA_DIR): folder.mkdir(parents=True,exist_ok=True)
COLLECTION="local_pdf_knowledge"
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_URL="http://localhost:11434"
DEFAULT_MODEL="llama3.2"
CHUNK_SIZE,CHUNK_OVERLAP=900,150

st.set_page_config(page_title="Local PDF AI Chatbot",page_icon="📚",layout="wide")
st.title("📚 Chat with your PDF documents")
st.caption("Local-first PDF question answering — upload, index and ask.")

@st.cache_resource
def embedder():
    return SentenceTransformer(EMBEDDING_MODEL)

@st.cache_resource
def vector_collection():
    client=chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION,metadata={"hnsw:space":"cosine"})

@st.cache_resource
def splitter():
    return RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n",". "," ",""])

def extract_pages(data):
    pages=[]
    with fitz.open(stream=data,filetype="pdf") as pdf:
        for number,page in enumerate(pdf,start=1):
            text=re.sub(r"\n{3,}","\n\n",re.sub(r"[ \t]+"," ",page.get_text("text"))).strip()
            if text: pages.append((number,text))
    return pages

def index_pdf(upload):
    data=upload.getvalue()
    if not data.startswith(b"%PDF"): raise ValueError("Invalid PDF file.")
    digest=hashlib.sha256(data).hexdigest()
    source_id=digest[:24]
    pages=extract_pages(data)
    if not pages: raise ValueError("No selectable text found. This may be a scanned PDF; OCR is not included.")
    docs,metas,ids=[],[],[]
    for page_no,text in pages:
        for chunk_no,chunk in enumerate(splitter().split_text(text)):
            docs.append(chunk)
            metas.append({"source":upload.name,"source_id":source_id,"page":int(page_no),"chunk":int(chunk_no)})
            ids.append(hashlib.sha256(f"{digest}|{page_no}|{chunk_no}".encode()).hexdigest())
    vectors=embedder().encode(docs,normalize_embeddings=True,show_progress_bar=False).tolist()
    collection=vector_collection()
    old=collection.get(where={"source_id":source_id},include=["metadatas"])
    if old.get("ids"): collection.delete(ids=old["ids"])
    collection.add(ids=ids,documents=docs,metadatas=metas,embeddings=vectors)
    return len(pages),len(docs),source_id

def retrieve(question,k):
    collection=vector_collection()
    if collection.count()==0: raise RuntimeError("Upload and index at least one PDF first.")
    vector=embedder().encode([question],normalize_embeddings=True).tolist()[0]
    result=collection.query(query_embeddings=[vector],n_results=min(k,collection.count()),
        include=["documents","metadatas","distances"])
    return [{"text":d,"source":m.get("source","Unknown"),"source_id":m.get("source_id",""),
             "page":m.get("page","?"),"distance":float(dist)}
            for d,m,dist in zip(result["documents"][0],result["metadatas"][0],result["distances"][0])]

def generate_answer(question,hits,model):
    context="\n\n".join(f"[{h['source']}, page {h['page']}]\n{h['text']}" for h in hits)
    prompt=f"""Answer using ONLY the supplied document context. If the answer is absent, say you could not find it in the uploaded PDFs. Do not invent facts. Cite sources as [filename, page N].

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""
    response=requests.post(f"{OLLAMA_URL}/api/generate",
        json={"model":model,"prompt":prompt,"stream":False,"options":{"temperature":0.1}},timeout=180)
    response.raise_for_status()
    answer=response.json().get("response","").strip()
    if not answer: raise RuntimeError("Ollama returned an empty answer.")
    return answer

def indexed_files():
    data=vector_collection().get(include=["metadatas"])
    files={}
    for m in data.get("metadatas",[]) or []:
        sid=m.get("source_id","")
        if sid not in files: files[sid]={"name":m.get("source","Unknown"),"source_id":sid,"chunks":0}
        files[sid]["chunks"]+=1
    return list(files.values())

def delete_pdf(source_id):
    col=vector_collection()
    found=col.get(where={"source_id":source_id},include=["metadatas"])
    ids=found.get("ids",[])
    if ids: col.delete(ids=ids)
    return len(ids)

with st.sidebar:
    st.header("Settings")
    model=st.text_input("Local Ollama model",DEFAULT_MODEL)
    top_k=st.slider("Relevant passages",1,10,5)
    use_llm=st.toggle("Generate answers with Ollama",True)
    if st.button("Check Ollama connection"):
        try:
            r=requests.get(f"{OLLAMA_URL}/api/tags",timeout=5); r.raise_for_status()
            st.success("Ollama is running.")
            installed=[x.get("name","") for x in r.json().get("models",[])]
            st.write("Installed models:",", ".join(installed) if installed else "None — run ollama pull llama3.2")
        except requests.RequestException: st.error("Ollama is not reachable. Start Ollama first.")

left,right=st.columns([1.5,1])
with left:
    st.subheader("1. Upload PDF documents")
    uploads=st.file_uploader("Choose PDF files",type=["pdf"],accept_multiple_files=True)
    if st.button("Upload and index PDFs",type="primary",disabled=not uploads):
        for file in uploads or []:
            try:
                with st.spinner(f"Indexing {file.name}..."):
                    pages,chunks,_=index_pdf(file)
                st.success(f"{file.name}: {pages} pages and {chunks} chunks indexed.")
            except Exception as exc: st.error(f"{file.name}: {type(exc).__name__}: {exc}")
with right:
    st.subheader("2. Knowledge base")
    files=indexed_files()
    st.metric("Indexed PDFs",len(files))
    st.metric("Stored chunks",sum(x["chunks"] for x in files))

st.divider()
st.subheader("3. Ask questions")
if "history" not in st.session_state: st.session_state.history=[]
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved sources"):
                for s in msg["sources"]: st.write(f"{s['source']} — page {s['page']} (distance {s['distance']:.3f})")

question=st.chat_input("Ask anything about your uploaded PDFs...")
if question:
    st.session_state.history.append({"role":"user","content":question})
    with st.chat_message("user"): st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching document chunks..."): hits=retrieve(question,top_k)
            if use_llm:
                try:
                    with st.spinner(f"Generating answer with {model}..."): answer=generate_answer(question,hits,model.strip())
                    st.caption(f"Generated locally with {model}.")
                except (requests.RequestException,ValueError,RuntimeError) as exc:
                    answer="Local LLM unavailable; showing retrieved passages instead.\n\n"+"\n\n".join(
                        f"**{h['source']} — page {h['page']}**\n\n{h['text']}" for h in hits)
                    st.caption(f"Retrieval fallback: {type(exc).__name__}.")
            else:
                answer="LLM generation is off. Relevant passages:\n\n"+"\n\n".join(
                    f"**{h['source']} — page {h['page']}**\n\n{h['text']}" for h in hits)
                st.caption("Retrieval-only mode.")
            st.markdown(answer)
            with st.expander("Retrieved sources"):
                for h in hits: st.write(f"{h['source']} — page {h['page']} (distance {h['distance']:.3f})")
            st.session_state.history.append({"role":"assistant","content":answer,"sources":hits})
        except Exception as exc:
            msg=f"Unable to answer: `{type(exc).__name__}: {exc}`"
            st.error(msg); st.session_state.history.append({"role":"assistant","content":msg})

with st.expander("Manage indexed PDFs"):
    for item in indexed_files():
        a,b=st.columns([4,1])
        a.write(f"**{item['name']}** — {item['chunks']} chunks")
        if b.button("Delete",key=f"del_{item['source_id']}"):
            count=delete_pdf(item["source_id"])
            st.success(f"Removed {count} chunks."); st.rerun()

st.caption("PDFs, embeddings and Chroma storage stay on this PC. Ollama requests go to localhost. The embedding model downloads once on first use. Scanned PDFs need OCR, not included here. Avoid exposing this local server to public networks.")
