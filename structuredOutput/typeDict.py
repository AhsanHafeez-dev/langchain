from typing import TypedDict,Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
a=ChatGoogleGenerativeAI()

class Person(TypedDict):
    name:str
    phone:str 
new_person:Person={"name":"23","phone":""}  


model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

