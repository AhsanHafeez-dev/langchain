from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import getpass
import os
from dotenv import load_dotenv
load_dotenv()
if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    os.environ["HUGGINGFACEHUB_API_TOKEN"] = getpass.getpass("Enter your token: ")
print(os.environ["HUGGINGFACEHUB_API_TOKEN"])
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    provider="auto",  # let Hugging Face choose the best provider for you
)

chat_model = ChatHuggingFace(llm=llm)
print(chat_model.invoke("what is graph rag"))