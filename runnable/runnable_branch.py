from langchain.schema.runnable import RunnableSequence,RunnableLambda,RunnableParallel,RunnablePassthrough,RunnableBranch
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
from langchain_google_genai import ChatGoogleGenerativeAI

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
parser=StrOutputParser()

template=PromptTemplate(template='create a detail report  about {topic}',input_variables=['topic'])
template2=PromptTemplate(template='create a summary about {text}',input_variables=['text'])

word_count = RunnableLambda(lambda text : len(text.split(' ')) )

report_generation=template | model | parser 

branch_chain=RunnableBranch(
    (lambda x:len(x.split())<100,RunnablePassthrough()),
    (lambda x:len(x.split())>100,template2 | model | parser ),
    RunnableLambda(lambda x: "not found")
)

final_chain = report_generation | branch_chain
result = final_chain.invoke({'topic':'ai'})
print(result)

