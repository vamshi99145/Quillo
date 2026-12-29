# Quillo

Chat with your PDF and get answers with page citations.

**Live app:** https://quillo.streamlit.app/

## Screenshots

### Upload a PDF
![Uploading a PDF in Quillo](images/demo1.png)

### See how it answers
![Quillo answering with page citations](images/demo2.png)


## Tech stack
Python, LangChain, Gemini, FAISS, Streamlit

## How it works
1. Reads the PDF and splits the text into chunks.
2. Creates embeddings and finds the most relevant chunks.
3. Sends them to Gemini, which answers with page numbers.