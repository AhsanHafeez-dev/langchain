from langchain.schema.runnable import RunnableSequence,RunnablePassthrough,RunnableParallel
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
parser=StrOutputParser()

passthrough=RunnablePassthrough()



template=PromptTemplate(template='create a joke about {topic}',input_variables=['topic'])
template2=PromptTemplate(template='create a description about {text}',input_variables=['text'])

joke_generator = template | model | parser 


parallel_chain=RunnableParallel({
    'des':template2 | model | parser,
    'pass':passthrough
})

final_chain = joke_generator | parallel_chain
result=final_chain.invoke({'topic':'coding'})
print(result['pass'])

