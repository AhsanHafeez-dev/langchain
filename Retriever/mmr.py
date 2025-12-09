#  Maximal Marginal Relevance
def pr(results):
    for i,doc in enumerate(results):
        print(f"\n----Result {i+1}")
        print(f"\ncontent\n{doc.page_content}")
from langchain_core.documents import Document

# Sample documents
docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv 

load_dotenv()

vector_store=FAISS.from_documents(
    documents=docs,
    embedding=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')

   
)

retriever=vector_store.as_retriever(search_type='mmr',search_kwargs={'k':3,'lambda_mult':0.5})

query='what is langchian'

results=retriever.invoke(query)
pr(results)


