#DocuQuery: Multi-Document RAG Knowledge Engine
#LangChain, Hugging Face Embeddings, ChromaDB, Groq / Ollama, Python
print(2)

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

#Initializing embedding and llm
print("loading hugging face embedding")
embedding=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device":"cpu"}
)

llm=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.1 # for factual and grounded answers
)

#document ingestion and chunking
def load_and_split(file_path:str):
    print(f"loading and chunking document : {file_path}")
    if(file_path.endswith(".pdf")):
        loader=PyPDFLoader(file_path)
    else:
        loader=TextLoader(file_path)

    docs=loader.load()

    #splitting into chunks
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n","\n"," ",""]
    )
    return splitter.split_documents(docs)


#vector store
def create_vector_store(chunks,db_dir="./chroma_rag_db"):
    print("indexing to chromadb")
    vector_store=Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=db_dir,
        collection_metadata={"hnsw:space":"cosine"}
    )
    return vector_store

#format retrieved document with source attribution
def format_docs_with_sources(docs):
    formatted=[]
    for doc in docs:
        source=doc.metadata.get("source","Unknown")
        page=doc.metadata.get("page",0)
        formatted.append(f"\n{doc.page_content}")
    return "\n\n----\n\n".join(formatted)

#rag chain construction
def build_rag_chain(retriever):
    system_prompt=(
        "You are an enterprise knowledge assistant."
        "Answer the question using ONLY the provided context"
        "If the answer cannot be deduced from the context, explicitly state:"
        "'Information not found in the context'"
        "Always cite the source/page reference given in the context.\n"
        "Context:\n{context}"
    )

    prompt=ChatPromptTemplate.from_messages(
        [
            ("system",system_prompt),
            ("user","{question}")
        ]
    )

    chain=(
        {"context":retriever 
        | format_docs_with_sources,
        "question":RunnablePassthrough()  
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


#execution
if __name__=="__main__":
    sample_file="sample_policy.txt"
    with open(sample_file,"w") as f:
       f.write(
            "Company Security Policy Section 4.2:\n"
            "All cloud microservices communicating across VPC boundaries must authenticate via mutual TLS (mTLS) "
            "and sign request payloads using RS256 JWT tokens issued by the internal Key Vault.\n"
            "Token expiration must not exceed 15 minutes."
        )
    chunks=load_and_split(sample_file)
    vector_db=create_vector_store(chunks)

    #retrieve top 2 relevant chunks
    retriever=vector_db.as_retriever(search_kwargs={"k":2})
    rag_chain=build_rag_chain(retriever)

    query="what is the maximum token expiration permitted for cross-vpc microservices?"
    print(f"asking {query}\n")
    response=rag_chain.invoke(query)
    print(f"response: {response}")

