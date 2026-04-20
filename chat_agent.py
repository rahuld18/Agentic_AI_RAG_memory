"""
Conversational RAG Agent Module

This module represents the "Retrieval and Generation" phase of RAG.
It loads the previously built FAISS vector database, accepts user questions, 
retrieves relevant data, and uses an LLM to generate an answer while maintaining conversation memory.
"""

import os

# IMPORT EXPLANATION: dotenv
# python-dotenv loads environment variables from a .env file.
from dotenv import load_dotenv

# IMPORT EXPLANATION: langchain_huggingface & langchain_community
# We must use the exact SAME embedding model we used during ingestion to search the database.
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# IMPORT EXPLANATION: langchain_google_genai
# The wrapper for interacting with Google's Gemini models.
from langchain_google_genai import ChatGoogleGenerativeAI

# IMPORT EXPLANATION: LangChain Chains
# Chains are sequences of operations. 
# - create_history_aware_retriever: Rewrites questions using chat history.
# - create_retrieval_chain: Ties retrieval to answering.
# - create_stuff_documents_chain: "Stuffs" all retrieved chunks into the prompt context.
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# IMPORT EXPLANATION: LangChain Prompts & Messages
# ChatPromptTemplate: Helps construct structured prompts.
# MessagesPlaceholder: A special tag where lists of messages (like chat history) can be injected.
# HumanMessage & AIMessage: Represent human and AI roles in the conversation.
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# Initialize environment
load_dotenv()

# Check for API key
if not os.environ.get("GOOGLE_API_KEY"):
    print("ERROR: GOOGLE_API_KEY not found in environment.")
    print("Please create a .env file based on .env.example and add your key.")
    exit(1)

# The local directory where our database was saved by ingest.py
FAISS_INDEX_PATH = "faiss_index"

def load_vector_store():
    """
    Loads the pre-computed FAISS vector database from disk.
    If it doesn't exist, it means the user skipped the ingestion step.
    """
    if not os.path.exists(FAISS_INDEX_PATH):
        print(f"Error: Could not find FAISS index at '{FAISS_INDEX_PATH}'.")
        print("Please run `python ingest.py` first to create the knowledge database.")
        exit(1)
        
    # We must instantiate the exact same embeddings model used to build the DB
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Load the FAISS index from the local folder
    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True # Required by LangChain when loading pickle files you created yourself.
    )
    return vector_store

def create_agent():
    """
    Sets up the conversational RAG agent.
    
    EDUCATIONAL NOTES:
    This creates a robust RAG setup involving two distinct AI steps for each question:
    
    1. The "History Aware Retriever":
       If a user asks "Who is the CEO?", and then says "What is their favorite food?", 
       the retriever needs to know "their" refers to the CEO. Otherwise, searching the 
       Vector DB for the word "their" will fail completely.
       This step uses the LLM to rewrite the user's latest question into a standalone 
       query (e.g. "What is the CEO's favorite food?") BEFORE searching the Vector Database.
       
    2. The "Document Combination Chain" (The Answerer):
       Once we retrieve the relevant text blocks from FAISS using the standalone query, 
       we combine the text blocks + the chat history + the user's question, and feed 
       it ALL to the LLM to generate the final response.
    """
    # 1. Initialize the LLM
    # We use gemini-2.5-flash as it is extremely fast and cost-effective for conversational QA.
    # temperature=0.3 adds slight creativity while maintaining facts.
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    
    # 2. Setup the Retriever
    # We load our vector store and configure it as a 'retriever'.
    # search_kwargs={"k": 3} means "when asked a question, fetch the top 3 most relevant chunks".
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # 3. Setup the History Aware Retriever Prompt
    # This prompt is explicitly instructed to REWRITE the query, not answer it.
    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed and otherwise return it as is."
    )
    
    # Using LangChain templates, we inject the dynamic chat_history and user input.
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"), # This placeholder acts as our Short-term Memory injection point
        ("human", "{input}"),
    ])
    
    # We bind the LLM, the FAISS retriever, and the rewriting prompt together.
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )
    
    # 4. Setup the Final Answer Generation Prompt
    # This prompt tells the LLM to answer the question using ONLY the retrieved {context}.
    qa_system_prompt = (
        "You are an intelligent knowledge assistant. "
        "Use the following pieces of retrieved context to answer the question if applicable. "
        "If you don't know the answer based on the context, you may use your own general knowledge to answer. "
        "Keep your answer concise.\n\n"
        "Context:\n{context}" # This is where the retrieved FAISS chunks are automatically injected by LangChain
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # 5. Build the "Stuffing" Chain
    # "Stuffing" literally means stuffing all retrieved documents into the prompt context.
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # 6. Combine everything into the final Conversational Retrieval RAG Chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    return rag_chain

def start_chat():
    """
    Starts the interactive CLI chat loop with the agent.
    """
    print("Initializing Agent...")
    rag_chain = create_agent()
    
    print("\n" + "="*50)
    print("Welcome to your Personal Knowledge Agent!")
    print("Type 'quit' or 'exit' to end the chat.")
    print("="*50 + "\n")
    
    # SHORT-TERM MEMORY
    # This list holds the running conversation history for the CURRENT session.
    # It allows the agent to remember context. If the script restarts, this is erased.
    chat_history = []
    
    while True:
        # Get user command
        user_input = input("\nYou: ")
        
        # Exit condition
        if user_input.lower() in ['quit', 'exit']:
            print("Agent: Goodbye!")
            break
            
        if not user_input.strip():
            continue
            
        print("Agent: Thinking...")
        
        # Execution point: We invoke the unified RAG chain.
        # We pass the user's question, and our running transcript (chat history).
        response = rag_chain.invoke({
            "input": user_input,
            "chat_history": chat_history
        })
        
        # RAG chain returns a dictionary containing the final answer (among other traces).
        answer = response["answer"]
        print(f"\nAgent: {answer}")
        
        # MEMORY UPDATE
        # After we get an answer, we must update our Short-term Memory so it's ready 
        # for the user's next question! We append both sides of the dialogue.
        chat_history.extend((
            HumanMessage(content=user_input),
            AIMessage(content=answer),
        ))

if __name__ == "__main__":
    start_chat()
