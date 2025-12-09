from langchain.schema.runnable import RunnableParallel
from langchain_core.prompts import PromptTemplate 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
parser= StrOutputParser()
prompt_tweet=PromptTemplate(template='create a tweet about {topic}',input_variables=['topic'])
prompt_linked_in=PromptTemplate(template='create a linked in post about {topic}',input_variables=['topic'])


chain1= prompt_tweet | model | parser
chain2 = prompt_linked_in | model |parser


parallel_chain=RunnableParallel(
    {
        'tweet':prompt_tweet | model | parser,
        'linked_in':prompt_linked_in | model | parser
        }
    )

result=parallel_chain.invoke({'topic':'google Alpha Evolve'})
print(result)