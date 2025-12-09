from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import Neo4jGraph
from google.api_core.exceptions import ResourceExhausted
import time
from dotenv import load_dotenv
load_dotenv()
llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

directory_loader=DirectoryLoader(
    path="books",
    glob="*.pdf",
    loader_cls=PyPDFLoader
)

print("initilized loader")
print("loading docs ...")

docs=directory_loader.load()
print("initializing docs")
length=len(docs)
print("len of documents",length)
i=0
transformer=LLMGraphTransformer(llm=llm)
print("transforming documents...")
graph_documents=[]
while i < length:
    try:
        print(f"coverting docs {i} to {i+10}.......")
        graph_documents+=transformer.convert_to_graph_documents(documents=docs[i:i+10])
        i+=10
    except ResourceExhausted as e:
        print("resouce exhasution waiting 60 sec")
        time.sleep(61)
        graph_documents+=transformer.convert_to_graph_documents(documents=docs[i:i+10])
        i+=10




neo4j=Neo4jGraph()

neo4j.add_graph_documents(graph_documents=graph_documents)