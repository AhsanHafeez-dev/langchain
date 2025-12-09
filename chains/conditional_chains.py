from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.runnable import RunnableParallel
from pydantic import BaseModel
from typing import Literal
from langchain.schema.runnable import RunnableParallel,RunnableBranch,RunnableLambda
load_dotenv()

class Output(BaseModel):
    sentinment : Literal['pos','neg']

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

parser=PydanticOutputParser(pydantic_object=Output)
parser2=StrOutputParser()

template=PromptTemplate(template='analyze the sentinment of following review {feedback}\n {format_instruction}',input_variables=['feedback'],partial_variables={'format_instruction':parser.get_format_instructions()})

classifier_chain = template | model | parser

pos_template=PromptTemplate(template='Give the appropiate feedback of following positive review about out product only speciffic to this feedback {feedback}'
                            ,input_variables=['feedback'])

neg_template=PromptTemplate(template='Give the appropiate feedback of following negative review about our product only specific to thid feedback {feedback}'
                            ,input_variables=['feedback'])

branch_chain=RunnableBranch(
    (lambda x:x.sentinment == 'pos' , pos_template  | model  | parser2  ),
    (lambda x:x.sentinment == 'neg' , neg_template  | model  |  parser2 ),
    RunnableLambda(lambda x:'could not find sentiment')
)

final_chain = classifier_chain | branch_chain | parser2
result=final_chain.invoke({'feedback':'thats the best phone i have ever seen in my life'})
print(result)