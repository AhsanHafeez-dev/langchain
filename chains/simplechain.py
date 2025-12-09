from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()

class facts(BaseModel):
    fact1:str
    fact2:str
    fact3:str

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

parser=PydanticOutputParser(pydantic_object=facts)

template=PromptTemplate(
    template='write about {topic}\n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
    )
chain = template | model | parser 
# print(chain.invoke({'topic':'black hole'}))

chain.get_graph().print_ascii()

