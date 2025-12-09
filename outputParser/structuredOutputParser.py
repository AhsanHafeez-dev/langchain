from langchain.output_parsers import StructuredOutputParser ,ResponseSchema
from langchain_huggingface import ChatHuggingFace , HuggingFaceEndpoint 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()


# llm=HuggingFaceEndpoint(
#     repo_id='deepseek-ai/DeepSeek-R1-0528',
#     task='text-generation',
#     max_new_tokens=512,
#     do_sample=False,
#     repetition_penalty=1.03,
#     provider='auto'
# )

# model=ChatHuggingFace(llm=llm)

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')

schema=[
    ResponseSchema(name='fact_1',description='fact 1 about topic'),
    ResponseSchema(name='fact_2',description='fact 1 about topic'),
    ResponseSchema(name='fact_3',description='fact 1 about topic')
]

parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(
    template='give me three facts about {topic} \n {format_instruction} ',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
    )

prompt=template.invoke({'topic':'black hole'})


# result=model.invoke(prompt)
# print(result.content)
# parsed_result=parser.parse(result.content)
# print(parsed_result)

chain = template  |  model | parser 
parsed_result=chain.invoke({'topic':'black hole'})
print(parsed_result)