from langchain_chroma import Chroma
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_community.storage.sql import SQLStore
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain.embeddings import AzureOpenAIEmbeddings
from langchain_openai import AzureChatOpenAI
import os
from operator import itemgetter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from split_text_img import split_image_text_types
load_dotenv()
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"

openai_embed_model = AzureOpenAIEmbeddings(
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_EMBD_API_VERSION"),
    azure_deployment=os.getenv("AZURE_EBMD_DEPLOYMENT"), 
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    chunk_size= 1024
)

chatgpt = AzureChatOpenAI(
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_deployment=os.getenv("AZURE_DEPLOYMENT"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    temperature=0,
)
def get_retriever():

    db_url = "sqlite:///./docs.sqlite"  
    store = SQLStore(namespace="my_docs", db_url=db_url)

    chroma_db = Chroma(
        collection_name="mm_rag",
        embedding_function=openai_embed_model,
        persist_directory="./chroma_db"
    )

    id_key = "doc_id"
    retriever = MultiVectorRetriever(
        vectorstore=chroma_db,
        docstore=store,
        id_key=id_key,
    )
    return retriever



def multimodal_prompt_function(data_dict):
    """
    Create a multimodal prompt with both text and image context.

    This function formats the provided context from `data_dict`, which contains
    text, tables, and base64-encoded images. It joins the text (with table) portions
    and prepares the image(s) in a base64-encoded format to be included in a message.

    The formatted text and images (context) along with the user question are used to
    construct a prompt for GPT-4o
    """
    formatted_texts = "\n".join(data_dict["context"]["texts"])
    messages = []

    # Adding image(s) to the messages if present
    if data_dict["context"]["images"]:
        for image in data_dict["context"]["images"]:
            image_message = {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image}"},
            }
            messages.append(image_message)

    # Adding the text for analysis
    text_message = {
        "type": "text",
        "text": (
            f"""You are an chatbot named 'Lexi' for answering the questions of the visitors of a website.
                 you have a happy personality . and always ready to help.
                tasked with understanding detailed information and trends from text documents,
                data tables, and charts and graphs in images.
                You will be given context information below which will be a mix of text, tables, and images usually of charts or graphs.
                Use this information to provide answers related to the user question.
                Do not make up answers, use the provided context documents below and answer the question to the best of your ability.
                if it exists equetion put it inside $$  $$ to interprit math to print in a good way.
                if you did not found answers using context please refuse to answer politely in short that 'please ask questions related to the research papers'.
                if question is not related to the the context/ Docs then ask to stay to the topic.
                allow answering welcome and goodbye text.

                User question:
                {data_dict['question']}

                Context documents:
                {formatted_texts}

                Answer:
            """
        ),
    }
    messages.append(text_message)
    return [HumanMessage(content=messages)]


def multimodal_rag():
    retriever = get_retriever()
    # Create RAG chain
    multimodal_rag = (
            {
                "context": itemgetter('context'),
                "question": itemgetter('input'),
            }
                |
            RunnableLambda(multimodal_prompt_function)
                |
            chatgpt
                |
            StrOutputParser()
    )

    # Pass input query to retriever and get context document elements
    retrieve_docs = (itemgetter('input')
                        |
                    retriever
                        |
                    RunnableLambda(split_image_text_types))

    # Below, we chain `.assign` calls. This takes a dict and successively
    # adds keys-- "context" and "answer"-- where the value for each key
    # is determined by a Runnable (function or chain executing at runtime).
    # This helps in also having the retrieved context along with the answer generated by GPT-4o
    multimodal_rag_w_sources = (RunnablePassthrough.assign(context=retrieve_docs) # get data from mvr and store in context
                                                .assign(answer=multimodal_rag) # use input and context and generate response from llm and store in answer
    )

    return multimodal_rag_w_sources
 


