from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
import os 

load_dotenv()

llm=HuggingFaceEndpoint(
    repo_id='deepseek-ai/DeepSeek-R1-0528',
    task='text-generation',
    max_new_tokens=512,
    repetition_penalty=1.03,
    do_sample=False,
    provider='auto',
    temperature=1
)


model=ChatHuggingFace(llm=llm)
parser=JsonOutputParser()

template=PromptTemplate(
    template='give me a name,age,city of fictional character \n {format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction':parser.get_format_instructions()},

    )

prompt=template.format()
print("orignal prompt : ",prompt)
result=model.invoke(prompt)
print("model result : ",result)
parsed_result=parser.parse(result.content)
print("parsed result : ",parsed_result)


# chain=template | model | parser 
# parsed_result=chain.invoke({})
# print(parsed_result)