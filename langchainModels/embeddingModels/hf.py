import os
from dotenv import load_dotenv
import getpass



load_dotenv()
if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = getpass.getpass("Enter your token: ")
print(os.environ["HUGGINGFACEHUB_API_TOKEN"])

from langchain_huggingface import HuggingFaceEndpointEmbeddings

embeddings = HuggingFaceEndpointEmbeddings(
    
    model="BAAI/bge-base-en-v1.5",
    task="feature-extraction",
)
text="hwllo world"
query_result = embeddings.embed_query(text)
print(f"size of embedding {len(query_result)}")
print(f"first five elemens{query_result[:5]}")

