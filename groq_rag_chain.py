
from langchain_community.tools import DuckDuckGoSearchRun  # web search tool
import os  # access environment variables and file system
import numpy as np  # used to convert embeddings to float32 format
import pdfplumber  # extracts text, tables, images from PDF files
from dotenv import load_dotenv  # reads API keys from the .env file
#from pinecone import Pinecone  # connects to Pinecone vector database
from langchain_groq import ChatGroq  # Groq LLM - generates the final answer
from langchain_pinecone import PineconeVectorStore  # LangChain connector to Pinecone
from langchain_text_splitters import RecursiveCharacterTextSplitter  # splits PDF text into chunks
from langchain_classic.chains import create_retrieval_chain  # wires retrieval + answering into one pipeline
from langchain_classic.chains.combine_documents import create_stuff_documents_chain  # stuffs chunks into the prompt
from langchain_core.prompts import ChatPromptTemplate  # structures the system + human prompt
from langchain_core.embeddings import Embeddings  # base class for our custom Gemini embeddings
from langchain_core.documents import Document  # wraps text + metadata into one object
#import google.generativeai as genai  # Google Gemini - converts text to vectors (embeddings)
from typing import List  # type hints - makes function signatures clearer
#from research_sources import get_research_context
from research_sources import get_research_context  # arXiv + Wikipedia search



# Load all API keys from .env file
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# Configure Gemini
#genai.configure(api_key=GEMINI_API_KEY)



def read_data_from_doc(pdf_path):
    docs = []  # empty list to store all pages
    
    with pdfplumber.open(pdf_path) as pdf:  # open the PDF file
        for i, page in enumerate(pdf.pages):  # loop through every page
            
            text = page.extract_text() or ""  # extract plain text from page
            
            tables = page.extract_tables()  # extract any tables on the page
            table_text = "\n".join([
                "\n".join(["\t".join(cell if cell is not None else "" for cell in row) for row in table])
                for table in tables if table
            ]) if tables else ""  # convert tables into readable text format
            
            images = page.images  # detect images on the page
            image_text = f"[{len(images)} image(s) detected]" if images else ""  # note how many images found
            
            content = f"{text}\n\n{table_text}\n\n{image_text}".strip()  # combine text + tables + image note
            
            if content:  # only add page if it has some content
                docs.append(Document(page_content=content, metadata={"page": i + 1}))  # wrap in Document object with page number
    
    return docs  # return list of all pages as Document objects


def make_chunks(docs, chunk_len=1000, chunk_overlap=200):
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_len,      # each chunk will be maximum 1000 characters long
        chunk_overlap=chunk_overlap  # last 200 characters of each chunk are repeated in the next chunk
    )
    
    chunks = text_splitter.split_documents(docs)  # split all documents into smaller chunks
    
    return [Document(page_content=chunk.page_content, metadata=chunk.metadata) for chunk in chunks]  # return chunks as Document objects

from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"  # free, small, works offline
    )

#class GeminiEmbeddings(Embeddings):
    
 #   def __init__(self, api_key):
  #      genai.configure(api_key=api_key)
   #     self.model_name = "models/embedding-001"
    
    #def embed_documents(self, texts: List[str]) -> List[List[float]]:
     ####        content=text,
         #       task_type="retrieval_document"
          #  )["embedding"]
       # ) #for text in texts]
    
   # def embed_query(self, text: str) -> List[float]:
    #    response = genai.embed_content(
     #       model=self.model_name,
      #      content=text,
       #     task_type="retrieval_query"
        #)
        #return self._convert_to_float32(response["embedding"])
    
    #@staticmethod
    #def _convert_to_float32(embedding: List[float]) -> List[float]:
     #   return np.array(embedding, dtype=np.float32).tolist()



def initialize_vectorstore(docs):

    embeddings = get_embeddings()  # create embeddings object
    #embeddings = GeminiEmbeddings(api_key=GEMINI_API_KEY)  # create embeddings object
    #pc = Pinecone(api_key=PINECONE_API_KEY)  # connect to Pinecone
    vectorstore = PineconeVectorStore.from_documents(
        documents=docs,

        embedding=embeddings,

        
        index_name=PINECONE_INDEX_NAME
    )
    return vectorstore


system_prompt = """
You are an AI assistant answering questions based on retrieved documents. 
Use the provided context to answer the question.

- Discard irrelevant context: if the context does not match the question, ignore it.
- Prioritize accuracy: if the context does not provide a relevant answer, say "I don't know" instead of guessing.

Retrieved Context: {context}
Additional Context: {additional_context}
"""  # this is the instruction we give the LLM before every question

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),   # system message - tells LLM how to behave
    ("human", "{input}\n\nRetrieved Context: {context}\n\nAdditional Context: {additional_context}"),  # human message - the actual question
])


def create_chat_pipeline(vectorstore):
    
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",  # the Groq model we want to use
        temperature=0.75,              # 0 = very factual, 1 = more creative
        api_key=GROQ_API_KEY           # your Groq API key
    )
    
    retriever = vectorstore.as_retriever(
        search_type="similarity",      # find chunks by meaning similarity
        search_kwargs={"k": 4}         # return top 4 most relevant chunks
    )
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)  # wires LLM + prompt together
    
    return create_retrieval_chain(retriever, question_answer_chain)  # wires retriever + QA chain together


def create_search_prompt(query, context=""):
    # this prompt tricks the LLM into deciding whether web search is needed
    system_prompt = """You are a smart assistant designed to determine whether a query needs data from a web search or can be answered using a document database. 
    Consider the provided context if available. 
    If the query requires external information, no context is provided, irrelevant context is present, or latest information is required, then output the special token <SEARCH> 
    followed by relevant keywords extracted from the query to optimize for search engine results. 
    Ensure the keywords are concise and relevant. If document data is sufficient, simply return blank."""
    
    if context:
        return f"{system_prompt}\n\nContext: {context}\n\nQuery: {query}"
    
    return f"{system_prompt}\n\nQuery: {query}"


def check_search_needed(chain, query, context=""):
    # asks the LLM if web search is needed
    # returns (True, "search keywords") or (False, None)
    
    search_prompt = create_search_prompt(query, context)
    
    response = chain.invoke({
        "input": search_prompt,
        "additional_context": ""
    })
    
    answer = response["answer"]
    
    if "<SEARCH>" in answer:
        search_terms = answer.split("<SEARCH>")[1].strip()  # extract keywords after <SEARCH>
        return True, search_terms
    
    return False, None  # no search needed




def main(pdf_path, question, additional_context=""):
    
    docs = read_data_from_doc(pdf_path)        # step 1 - read the PDF
    
    chunks = make_chunks(docs)                  # step 2 - split into chunks
    
    vectorstore = initialize_vectorstore(chunks) # step 3 - embed and store in Pinecone
    
    chain = create_chat_pipeline(vectorstore)    # step 4 - create the RAG pipeline
    
    # step 5 - decide if web search is needed
    needs_search, search_terms = check_search_needed(chain, question, additional_context)
    
    if needs_search:
        print(f"\n🔍 Web search needed! Searching for: {search_terms}")
        
        search_tool = DuckDuckGoSearchRun()          # web search
        web_results = search_tool.run(search_terms)  # run web search
        
        research_results = get_research_context(search_terms)  # arXiv + Wikipedia
        
        # combine web results and research results together
        additional_context = f"{web_results}\n\n{research_results}"
        
        print(f"✅ All searches done! Combining context...\n")
    else:
        print("\n📄 PDF context is sufficient, no web search needed.\n")



    # step 6 - ask the question with all available context
    result = chain.invoke({
        "input": question,
        "additional_context": additional_context
    })
    
    return result["answer"]                      # step 7 - return the answer


if __name__ == "__main__":
    pdf_path = "s41573-019-0024-5.pdf"
    
    # Test 1 - this should NOT need web search (answer is in PDF)
    question = "What are the latest deep learning methods for drug discovery?"
    
    
    answer = main(pdf_path, question)
    print(answer)

