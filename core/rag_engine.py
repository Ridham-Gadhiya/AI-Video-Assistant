import os
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

load_dotenv()

def get_llm():
    llm = ChatMistralAI(
        model_name="mistral-small-latest",
        temperature=0.2,
        mistral_api_key=os.getenv("MISTRAL_API_KEY")
    )
    return llm

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(transcript: str):
    vector_store = build_vector_store(transcript)
    retriever = get_retriever(vector_store, k=6)
    llm = get_llm()

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system",
        """You are an expert meeting assistant. Answer the user's question accurately and thoroughly based on the meeting transcript context provided below.

Synthesize key details from the context to answer the question.
If the requested information is genuinely not mentioned or supported by the context, respond with:
"I could not find this information in the meeting transcript."

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain
    
def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k=6)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system",
        """You are an expert meeting assistant. Answer the user's question accurately and thoroughly based on the meeting transcript context provided below.

Synthesize key details from the context to answer the question.
If the requested information is genuinely not mentioned or supported by the context, respond with:
"I could not find this information in the meeting transcript."

Context from meeting transcript:
{context}""",
        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {   
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain    


def ask_question(rag_chain, question:str) -> str:
    print(f"Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"Answer: {answer}")
    return answer

