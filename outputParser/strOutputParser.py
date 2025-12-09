from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import getpass
import os

load_dotenv()

if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = getpass.getpass("Enter your token: ")

llm=HuggingFaceEndpoint(
    repo_id='deepseek-ai/DeepSeek-R1-0528',
    task='text-generation',
    max_new_tokens='512',
    do_sample=False,
    repetition_penalty=1.03,
    provider=   'auto'
    
    )

model=ChatHuggingFace(llm=llm)
parser=StrOutputParser()

template1=PromptTemplate(template='write a detailed report on the {topic}',input_variables=['topic'])
template2=PromptTemplate(template='write a 5 line summary of following {text}',input_variables=['text'])

# prompt1=template1.invoke({'topic':'black hole'})
# result=model.invoke(prompt1)
# prompt2=template2.invoke({'text':result.content})
# result=model.invoke(prompt2)
# print(result.content)

chain= template1 | model | parser | template2 | model | parser 
result=chain.invoke({'topic':'black hole'})
print(result)