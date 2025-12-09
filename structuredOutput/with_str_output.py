from dotenv import load_dotenv
from typing import TypedDict,Annotated
from langchain_google_genai import ChatGoogleGenerativeAI 

class summary(TypedDict):
    reviewSummary : Annotated[str ,""]
    sentinment    : Annotated[str,""]

load_dotenv()
model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
print("creating")
structuredModel=model.with_structured_output(summary)
print("invodking")
result=structuredModel.invoke('I recently purchased this product, and I have to say I’m pleasantly surprised by its quality. The build feels sturdy and well-made, and it looks even better in person than it did in the pictures. I’ve been using it daily for the past two weeks, and so far, it has worked exactly as advertised without any issues. The setup process was straightforward, and the instructions were clear. One thing I really appreciate is the attention to small details, which makes the user experience much better. The price felt a little high at first, but considering the quality, it’s definitely worth it. Overall, I’m very satisfied with my purchase and would happily recommend it to others looking for something reliable and stylish.')

print(result,type(result)) 