import streamlit as st
from pypdf import PdfReader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS


def show_error(e):
    message = str(e)
    if "429" in message or "RESOURCE_EXHAUSTED" in message:
        status.error("Limit is over. Wait a minute and try again. If it still fails, try tomorrow.")
    else:
        st.error(message)
    st.stop()


load_dotenv()
st.title("Quillo", anchor=False)
st.caption("Chat with your PDF. Please don't upload private documents.")

if "tokens" not in st.session_state:
    st.session_state.tokens = 0

status = st.empty()
status.info(f"Tokens used for answers: {st.session_state.tokens}")

pdf = st.file_uploader("Upload a PDF", type="pdf")

if pdf:
    reader = PdfReader(pdf)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

    chunks = []
    for number, page in enumerate(reader.pages, start=1):
        for piece in splitter.split_text(page.extract_text() or ""):
            chunks.append({"page": number, "text": piece})

    if not chunks:
        st.error("No text found. This PDF may be scanned.")
        st.stop()

    st.success(f"Read {len(reader.pages)} pages, created {len(chunks)} chunks")

    if st.session_state.get("file_id") != pdf.file_id:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        try:
            st.session_state.store = FAISS.from_texts(
                [c["text"] for c in chunks],
                embeddings,
                metadatas=[{"page": c["page"]} for c in chunks],
            )
        except Exception as e:
            show_error(e)
        st.session_state.file_id = pdf.file_id

    question = st.text_input("Ask a question about the PDF")

    if question:
        try:
            results = st.session_state.store.similarity_search(question, k=6)
            context = "\n\n".join(
                f"[Page {d.metadata['page']}]\n{d.page_content}" for d in results
            )
            prompt = f"""Answer using only the context below.
Cite page numbers like (page 1).
If the answer is not in the context, say you could not find it.

Context:
{context}

Question: {question}"""

            llm = ChatGoogleGenerativeAI(
                model="gemini-3.5-flash-lite", timeout=30, max_retries=1
            )
            with st.spinner("Getting the answer..."):
                response = llm.invoke(prompt)
        except Exception as e:
            show_error(e)

        usage = response.usage_metadata or {}
        st.session_state.tokens += usage.get("total_tokens", 0)
        status.info(f"Tokens used for answers: {st.session_state.tokens}")

        st.subheader("Answer")
        st.write(response.text)