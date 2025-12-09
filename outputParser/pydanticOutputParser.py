from pydantic import BaseModel,Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from typing import Optional
from langchain_core.output_parsers import PydanticOutputParser 

from dotenv import load_dotenv
load_dotenv()


model=ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    temperature=1
    )

class Person(BaseModel):
    name : str=Field(description='name of person')
    age : int = Field(gt=18)
    city : str 

parser=PydanticOutputParser(pydantic_object=Person )    

template=PromptTemplate(
    template='give me name,age,city of {place} person \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
    )


prompt=template.invoke({'place':'chinese'})
result=model.invoke(prompt)
parsed_result=parser.parse(result.content)
print(parsed_result)

# chain = template | model |  parser
# parsed_result=chain.invoke({'place':'chinese'})
# print(parsed_result)