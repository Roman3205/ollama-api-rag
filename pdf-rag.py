from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
import os

doc_path = './data/sample.pdf'
model = "llama3.2"
embeddings_model = 'nomic-embed-text'
embeddings_collection = "simple-rag"

def process_pdf(path):
    if not os.path.exists(path):
        print(f"File '{path}' does not exist.")
        return None
    loader = PyPDFLoader(path)
    data = loader.load_and_split()
    return data

def split_docs(data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = text_splitter.split_documents(data)
    return chunks

def create_vector_db(chunks):
    vector_db = Chroma.from_documents(chunks, OllamaEmbeddings(model=embeddings_model), collection_name=embeddings_collection)
    return vector_db

def create_retriever(vector_db):
    llm = ChatOllama(model=model)

    query_prompt = PromptTemplate(input_variables=["question"], template="You are an AI language model assistant, Your task is to generate five different versions of the question that have the same meaning as the original question. The question is: {question}")

    retriever = MultiQueryRetriever.from_llm(
        retriever=vector_db.as_retriever(), llm=llm, prompt=query_prompt
    )

    return retriever

def create_chain(retriever):
    template = """
    Answer the question based only on the following context: {context}
    Question: {question}
    """

    prompt = ChatPromptTemplate.from_template(template)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | ChatOllama(model=model)
        | StrOutputParser()
    )
    return chain

def main():
    data = process_pdf(doc_path)
    if data is None:
        return
    
    chunks = split_docs(data)
    print(f"Document split into {len(chunks)} chunks.")

    vector_db = create_vector_db(chunks)
    print("Vector database created.")

    retriever = create_retriever(vector_db)
    print("Retriever created.")

    chain = create_chain(retriever)
    print("Chain created.")

    res = chain.invoke("How many pages are in the document?")
    print(res)

if __name__ == "__main__":
    main()