import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI # Change this line
from langchain.prompts import ChatPromptTemplate

# Load env
load_dotenv()
# Change the environment variable name
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- Initialize LLM ---
# Change the class and model name

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.5)
# --- Prompt Template ---
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful personal AI assistant."),
    ("user", "{question}")
])

def ask_ai(question):
    # LangChain v0.1.7 and newer use .invoke() instead of __call__()
    # This also resolves the deprecation warning you were getting
    response = llm.invoke(prompt.format_messages(question=question))
    return response.content

# --- MAIN ---
if __name__ == "__main__":
    while True:
        q = input("Ask me anything (type 'exit' to quit): ")
        if q.lower() == "exit":
            break
        print("🤖:", ask_ai(q))