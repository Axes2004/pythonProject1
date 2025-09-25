import os
import pandas as pd
import urllib.parse
import psycopg2
from sqlalchemy import create_engine, text
from langchain_community.llms import Ollama
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain.agents import create_sql_agent
from langchain.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit

# --- LLM and Embedding Setup ---
embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = ChatOllama(model="phi3")

# --- SQL Agent Setup ---
DB_HOST = "localhost"
DB_NAME = "your_db_name"
DB_USER = "your_db_user"
DB_PASS = "your_db_password"
DB_PORT = "5432"

db_url = f"postgresql://{DB_USER}:{urllib.parse.quote_plus(DB_PASS)}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
db = SQLDatabase.from_uri(db_url)
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
sql_agent = create_sql_agent(llm=llm, toolkit=toolkit, agent_type="openai-tools", verbose=True)

# --- Vector Store Setup (for RAG) ---
# This now queries the PostgreSQL database directly
def get_retriever():
    engine = create_engine(db_url)
    with engine.connect() as connection:
        query = text("SELECT * FROM argo_data LIMIT 100")
        df = pd.read_sql_query(query, connection)
    
    documents = [
        f"ARGO float at ({row.get('latitude', 'NA')}, {row.get('longitude', 'NA')}), "
        f"depth {row.get('depth', 'NA')}m recorded temperature {row['temperature']} and "
        f"salinity {row['salinity']}."
        for _, row in df.iterrows()
    ]
    vectorstore = DocArrayInMemorySearch.from_texts(documents, embeddings)
    return vectorstore.as_retriever()

# --- Combined RAG and SQL Chain ---
def get_answer(user_query):
    if any(keyword in user_query.lower() for keyword in ["compare", "average", "count", "show me"]):
        return sql_agent.invoke({"input": user_query})
    else:
        retriever = get_retriever()
        prompt_template = ChatPromptTemplate.from_template(
            """Answer the question based only on the following context: {context}\n\nQuestion: {question}"""
        )
        rag_chain = prompt_template | llm | StrOutputParser()
        context = retriever.invoke(user_query)
        return rag_chain.invoke({"context": context, "question": user_query})