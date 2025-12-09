from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
a=embeddings.embed_query("ahsan")
print("size of gemini embedding : ",len(a))
print("first five elements : ",a[:5])