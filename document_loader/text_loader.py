from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv

load_dotenv()


loader=TextLoader('cricket.txt',encoding='utf-8')
docs=loader.load()




# print(docs)
# print(len(docs))
# print(type(docs))
# print(type(docs[0]))
# print(docs[0].page_content)
# print(docs[0].metadata)



model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
parser=StrOutputParser()
template=PromptTemplate(template='write summary of following poem {text}',input_variables=['text'])

chain = template | model | parser
result=chain.invoke({'text':docs[0].page_content})
print(result)