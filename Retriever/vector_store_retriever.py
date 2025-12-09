from dotenv import load_dotenv
from langchain_chroma import Chroma 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
load_dotenv()

# Step 1: Your source documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

vector_store=Chroma.from_documents(
    documents=documents,
    embedding=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')    ,
    persist_directory='chroma_db',
    collection_name='sample'
)

retriver=vector_store.as_retriever(search_kwargs={'k':2})

query='what is chroma used for'

results=retriver.invoke(query)

print(results)
