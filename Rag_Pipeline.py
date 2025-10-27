import os
import bs4

# FIX 1: Use correct, modular package for Text Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# FIX 2: Use correct, modular package for Prompts
from langchain_core.prompts import ChatPromptTemplate

# Keep other necessary imports
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

os.environ['LANGCHAIN_TRACING_V2'] = 'true'
os.environ['LANGCHAIN_ENDPOINT'] = 'https://api.smith.langchain.com'
os.environ['LANGCHAIN_API_KEY'] = 'your-api-key'
os.environ['OPENAI_API_KEY'] = 'your-api-key'

#### INDEXING ####

# Load Documents
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post-content", "post-title", "post-header")
        )
    ),
)
docs = loader.load()

# Split
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# Embed
vectorstore = Chroma.from_documents(documents=splits,
                                    embedding=OpenAIEmbeddings())

retriever = vectorstore.as_retriever()

#### RETRIEVAL and GENERATION ####

# Prompt (Local Definition to replace hub.pull("rlm/rag-prompt"))
template = """Answer the question based only on the following context:
{context}

Question: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# LLM
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

# Post-processing
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Chain
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Question
print(rag_chain.invoke("What is Task Decomposition?"))

# --- REMOVED/CLEANED UP CODE BELOW ---

# The original code's token/embedding/similarity functions were incomplete or
# used undefined variables (question, document). They have been removed
# for a cleaner, working RAG pipeline.

# The second document loading, splitting, and indexing section was redundant,
# leading to two vectorstores and two different prompt definitions.
# This has been cleaned up to use the first, working RAG chain.

# The final, redundant RAG chain call has also been removed.