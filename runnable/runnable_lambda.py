from langchain.schema.runnable import RunnableParallel,RunnableLambda,RunnablePassthrough
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
parser=StrOutputParser()

template=PromptTemplate(template='create a 1 joke about {topic}',input_variables=['topic'])

word_count = RunnableLambda(lambda text : len(text.split(' ')) )
joke_generation = template | model | parser 
parallel_chain = RunnableParallel({
    'word_count' :  word_count,
    'joke' : RunnablePassthrough()

})

final_chain  = joke_generation | parallel_chain

result = final_chain.invoke({'topic':'black hole'})
print(result)