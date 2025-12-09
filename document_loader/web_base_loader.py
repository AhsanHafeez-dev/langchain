from langchain_community.document_loaders import SeleniumURLLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate 
from dotenv import load_dotenv 
load_dotenv()

model=ChatGoogleGenerativeAI(model='gemini-2.5-flash')
prompt = PromptTemplate(
    template='Answer the following question \n {question} from the following text - \n {text}',
    input_variables=['question','text']
)

parser = StrOutputParser()

url = 'https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-sequoia-mc7x4hn-a/p/itmdc5308fa78421'
url="https://www.facebook.com/groups/nayspak/permalink/10163275077588965/?rdid=2lDwd6iVg2VRJftf#"
loader = SeleniumURLLoader([url])

docs = loader.load()

print(docs)
# chain = prompt | model | parser

# print(chain.invoke({'question':'What is the page that we are talking about?', 'text':docs[0].page_content}))