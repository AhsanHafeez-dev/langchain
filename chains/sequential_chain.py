from langchain_core.prompts import PromptTemplate 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

template=PromptTemplate(template='write detail report on {topic}',input_variables=['topic'])
template2=PromptTemplate(template='summarize following {text}',input_variables=['text'])

parser=StrOutputParser()

chain = template | model | parser | template2 | model | parser
print(chain.invoke({'topic':'blackhole'}))

chain.get_graph().print_ascii()

