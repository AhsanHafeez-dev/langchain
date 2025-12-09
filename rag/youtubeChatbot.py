from langchain_google_genai import ChatGoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv
load_dotenv()
llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash')


from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api.formatters import TextFormatter

def get_transcript(video_id="Gfr50f6ZBvo", languages=['en']):
    """
    Fetches the transcript of a YouTube video.

    Args:
        video_id (str): The ID of the YouTube video (not the full URL).
        languages (list): List of language codes in priority order.
                          Default is English ['en'].

    Returns:
        str: The transcript as plain text (no timestamps).
    Raises:
        Exception: If no transcript is available or error occurs.
    """
    # Get list of available transcripts
    ytt=YouTubeTranscriptApi()
    transcript_list = ytt.list(video_id=video_id)

    # Try to find a transcript in one of the desired languages
    # Prefer manually created, then generated
    transcript = transcript_list.find_transcript(languages)
    if transcript is None:
        # fallback: try generated transcript
        transcript = transcript_list.find_generated_transcript(languages)
    if transcript is None:
        raise Exception(f"No transcript available for video {video_id} in languages {languages}")
    
    # Fetch the transcript snippets (with timestamps etc.)
    fetched = transcript.fetch()
    
    # Use a formatter to get plain text
    formatter = TextFormatter()
    text = formatter.format_transcript(fetched)
    
    return text


# step 1
transcript=get_transcript("Gfr50f6ZBvo",languages=["en","hi"])

# step 2 chunking or splitter
splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks=splitter.create_documents([transcript])


# embedding and storing vcector
# embeddings=GoogleGenerativeAIEmbeddings(model='models/gemini-embedding-001')
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
vector_store=FAISS.from_documents(chunks,embeddings)


# retriever

retriver=vector_store.as_retriever(search_type='similarity',search_kwargs={"k":4})

# query="what is deepmind"
# retreived_document=retriver.invoke(query)
# print(f"for query : {query}\nfetched document : {retreived_document}")

prompt = PromptTemplate(
    template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
    input_variables = ['context', 'question']
)
question          = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"
retrieved_docs    = retriver.invoke(question)
context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
final_prompt = prompt.invoke({"context": context_text, "question": question})   
answer = llm.invoke(final_prompt)
print(answer.content)



