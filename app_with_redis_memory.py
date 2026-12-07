import os
import streamlit as st
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from chromadb import Documents, EmbeddingFunction, Embeddings
from langchain.docstore.document import Document
import chromadb
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
import google.generativeai as genai

def _load_api_key():
    """Read the key from the environment or .streamlit/secrets.toml (never hard-code it)."""
    if os.environ.get("GOOGLE_API_KEY"):
        return os.environ["GOOGLE_API_KEY"]
    try:
        import tomllib
        with open(os.path.join(".streamlit", "secrets.toml"), "rb") as f:
            return tomllib.load(f)["GOOGLE_API_KEY"]
    except (FileNotFoundError, KeyError):
        raise RuntimeError("Set GOOGLE_API_KEY as an environment variable or in .streamlit/secrets.toml")

GOOGLE_API_KEY = _load_api_key()

genai.configure(api_key=GOOGLE_API_KEY)
PATH = "db"

class GeminiEmbeddingFunction(EmbeddingFunction):

    def __call__(self, input: Documents) -> Embeddings:
        gemini_api_key = GOOGLE_API_KEY
        if not gemini_api_key:
            raise ValueError(
                "Gemini API Key not provided. Please provide GEMINI_API_KEY as an environment variable")
        genai.configure(api_key=gemini_api_key)
        model = "models/gemini-embedding-001"
        title = "Custom query"
        return genai.embed_content(model=model,
                                   content=input,
                                   task_type="retrieval_document",
                                   title=title)["embedding"]

def load_chroma_collection(path, name):

    chroma_client = chromadb.PersistentClient(path=path)
    db = chroma_client.get_collection(
        name=name, embedding_function=GeminiEmbeddingFunction())

    return db

def user_input(user_question, session_id):
    db = load_chroma_collection(PATH, name="rag")
    passages = db.query(query_texts=[user_question], n_results=3)['documents'][0]
    docs = []
    for item in range(len(passages)):
        page = Document(page_content=passages[item],
                        metadata={"source": "local"})
        docs.append(page)
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
                                   client=genai,
                                   temperature=0.3,
                                   google_api_key=GOOGLE_API_KEY
                                   )

    prompt = ChatPromptTemplate.from_messages(
    [
        MessagesPlaceholder(variable_name="history"),
        ("human", """
            Always use the provided PASSAGE and your own knowledge to answer the user's query. If you do not find a direct answer in the PASSAGE, use the most relevant information you can extract from the PASSAGE to respond to the query. Do not look for an exact match in the PASSAGE; if any part of the question relates to the PASSAGE, use that information to answer.
            If the information from the PASSAGE is insufficient, use your previous knowledge to answer the user's question. Ignore the case of PASSAGE and QUESTION.
            If the user asks for a training plan, such as "give me a training plan," "give me OBDX training plan," or "share training plan with me," provide the complete OBDX Trainer Plan from start to finish.
            If the user completes a course and asks for the next steps, recommend taking a quiz to assess their understanding and generate an appropriate quiz for them. For questions of quiz use PASSAGE and your own knowledge.         
            Evaluate Assesment status on basis of answers provided by user if status is passed provide him with next plan or if failed ask him to review previous plan and genertae previous plan for him whose assesment is going on.
            If the user encounters a problem related to coding or OBDX, use the provided PASSAGE and any relevant history to give a relevant and accurate answer.
            For general IT questions that are not specific to OBDX, provide relevant and accurate answers using previous knowledge and do not delve into unnecessary training details unless explicitly asked for them.
            Avoid providing specific code solutions unless explicitly asked for; instead, guide the user to find solutions themselves by suggesting relevant resources or steps.

            Important Notes:
            - Do not mention that I have provided you the passage or any text.
            - Remember previous context to maintain conversation continuity but dynamically adjust responses based on the relevance of the new query.
            - Avoid repeating apologetic responses when unable to find information. Instead, provide relevant knowledge from the context or ask for more details to assist better.
            
            QUESTION: '{user_question}'
            PASSAGE: '{context}'
        """)
    ]
)
    # chain = load_qa_chain(llm=model, chain_type="stuff", prompt=prompt)
    chain = prompt | model
    # Initialize the chat history
    
    with_message_history = RunnableWithMessageHistory(
        chain,
        get_message_history,
        input_messages_key="user_question",
        history_messages_key="history",
    )
    response =  with_message_history.invoke(
        {"context": passages, "user_question": user_question},
        config={"configurable": {"session_id": "abc123"}},
    )
    print(passages)

    return response

def clear_chat_history():
    st.session_state.messages = [
        {"role": "assistant", "content": "Ask me Questions about OBDX."}]
    st.session_state.chat_history = InMemoryChatMessageHistory()

def get_message_history(session_id: str) -> InMemoryChatMessageHistory:
    # Per-browser-session history kept in memory (no Redis needed).
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = InMemoryChatMessageHistory()
    return st.session_state.chat_history
def process_prompt(prompt):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = user_input(prompt, "abc123")
            placeholder = st.empty()
            full_response = ''
            for item in response.content:
                full_response += item
                placeholder.markdown(full_response)
            placeholder.markdown(full_response)
    if response is not None:
        message = {"role": "assistant", "content": full_response}
        
        st.session_state.messages.append(message)
def main():
    
    st.set_page_config(
        page_title="FSI Trainer",
        page_icon="🤖"
    )

    # Main content area for displaying chat messages
    st.title("Chat with FSI Trainer🤖")
    st.write("Welcome to the chat!")

     # Sample prompts
    sample_prompts = [
        "Give me training plan",
        "Share my training progress",
        "How to setup OHS"
    ]
    
    # Display sample prompts
    st.write("**Start with a question like:**")
    if "sample_prompt_processed" not in st.session_state:
        st.session_state.sample_prompt_processed = False
    
    # Create a grid using st.columns
    cols = st.columns(len(sample_prompts))  # Create columns for each prompt

    for i, prompt in enumerate(sample_prompts):
        with cols[i]:  # Assign each prompt to a column
            if not st.session_state.sample_prompt_processed:
                if st.button(prompt, key=prompt):
                    process_prompt(prompt)  # Assuming you have a process_prompt function
                    st.session_state.sample_prompt_processed = True
                

    st.sidebar.button('Clear Chat History', on_click=clear_chat_history)

    # Chat input
    # Placeholder for chat messages

    if "messages" not in st.session_state.keys():
        st.session_state.messages = [
            # {"role": "assistant", "content": "Ask me Questions about OBDX."}
            ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if prompt := st.chat_input():
        process_prompt(prompt)


if __name__ == "__main__":
    main()