from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os

doc_path = './data/sample.pdf'

model = "llama3.2"

if os.path.exists(doc_path):
    loader = PyPDFLoader(doc_path)
    data = loader.load_and_split()
else:
    print(f"File '{doc_path}' does not exist. Please provide a valid file path.")

print(data[0].page_content[:500])  # Print the first 500 characters of the first page content