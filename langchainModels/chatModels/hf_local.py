from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import getpass
import os
from dotenv import load_dotenv
load_dotenv()
if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = getpass.getpass("Enter your token: ")
print(os.environ["HUGGINGFACEHUB_API_TOKEN"])

llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)
model = ChatHuggingFace(llm=llm)

result = model.invoke("who is jhony sins")

print(result.content)