from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

from dotenv import load_dotenv
import os 

from langchain_neo4j import Neo4jGraph
import time
from google.api_core.exceptions import ResourceExhausted
load_dotenv()

documents : list[Document]  =    []
BASE_DIR="data"
csv_files=os.listdir(BASE_DIR)

print("LOADING DOCUMENTS ...")

for csv_file in csv_files:
    loader=CSVLoader(file_path=os.path.join(BASE_DIR,csv_file))
    a=loader.load()
    documents += a
    input(f"the length of {csv_file} is {len(a)}")

print("SUCCESSFULLY LOADED DOCUMENTS")

print("CONVERTING TO GRAPH DOCUMENTS ....")

transformer=LLMGraphTransformer(llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash"))
try:
    
    graph_documents=transformer.convert_to_graph_documents(documents=documents)
    
except ResourceExhausted as e:
    print("Sleeping for 1 minutes because per minute quota exhausted")
    time.sleep(61)
    graph_documents=transformer.convert_to_graph_documents(documents=documents)

print("SUCCESSFULLY CONVERTED TO GRAPH DOCUMENTS NOW INSERTING IN GRAPH ...")
# print(graph_documents)



neo4j_graph=Neo4jGraph()
neo4j_graph.add_graph_documents(graph_documents=graph_documents)
