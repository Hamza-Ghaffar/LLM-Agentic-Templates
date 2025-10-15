# app.py
# This script implements a basic chatbot application using LangChain concepts from the provided notebook.
# It maintains conversation history per session, trims messages to manage token limits, uses a prompt template,
# and processes user inputs in a loop until the user exits.
# The end goal matches the described flowchart: handle user input, retrieve/add to session history,
# trim messages, pass to prompt, invoke model, add AI response to history, and update the store.

# To enhance understanding for new users:
# - Added emoji icons (📥, 🔄, etc.) in comments to visually represent the flow of execution.
# - Highlighted built-in Python keywords/functions (e.g., 🔑 Built-in: def, input()) vs. custom/user-defined ones (e.g., 🛠️ Custom: get_session_history).
# - Flow icons guide the sequence, making the concept and execution path clearer.
# - Built-in elements use standard Python features; custom ones are defined in this script or imported from libraries.

import os  # 🛠️ Import: os module for environment variables (not built-in keyword, but standard library)
from dotenv import load_dotenv  # 🛠️ Import: dotenv for loading .env files (third-party library)

from langchain_community.chat_models import ChatOpenAI   # 🛠️ New lib Import: LangChain's OpenAI integration (third-party)
from langchain_core.messages import HumanMessage, AIMessage ,  SystemMessage  # 🛠️ Import: Message types from LangChain (third-party)
from langchain_community.chat_message_histories import ChatMessageHistory  # 🛠️ Import: History storage from LangChain (third-party)
from langchain_core.chat_history import BaseChatMessageHistory  # 🛠️ Import: Base history class from LangChain (third-party)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # 🛠️ Import: Prompt tools from LangChain (third-party)
from langchain_core.messages import trim_messages  # 🛠️ Import: Message trimmer from LangChain (third-party)
from langchain_core.runnables.history import RunnableWithMessageHistory  # 🛠️ Import: History runnable from LangChain (third-party)
from langchain_core.runnables import RunnablePassthrough  # 🛠️ Import: Passthrough runnable from LangChain (third-party)
from operator import itemgetter  # 🛠️ Import: itemgetter from operator module (standard library)


# 📂 Load environment variables from .env file (e.g., API keys)
load_dotenv()  # 🛠️ Custom call: load_dotenv() from dotenv (third-party function)

# 🔧 Set up LangChain tracking (optional, for observability)
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")  # 🛠️ Custom: os.getenv() from os (standard library function)
os.environ["LANGCHAIN_TRACING"] = "true"  # 🔑 Built-in: String assignment (basic Python syntax)
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  # 🛠️ Custom: os.getenv() from os
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")  # 🛠️ Custom: os.getenv() from os

# 🤖 Initialize the language model (using OpenAI's gpt-4o as in the notebook)
model = ChatOpenAI(model="gpt-4o")  # 🛠️ Custom: ChatOpenAI class instantiation (from LangChain)

# 📚 Dictionary to store chat histories for different sessions (key: session_id, value: ChatMessageHistory)
store = {}  # 🔑 Built-in: Empty dict initialization (Python dict keyword)


# 🔍 Function to get or create chat history for a given session_id
def get_session_history(session_id: str) -> BaseChatMessageHistory:  # 🔑 Built-in: def keyword for function definition
    """
    Retrieve the chat history for the given session_id.
    If it doesn't exist, create a new ChatMessageHistory instance.
    """
    if session_id not in store:  # 🔑 Built-in: if keyword and 'not in' operator
        store[session_id] = ChatMessageHistory()  # 🛠️ Custom: ChatMessageHistory instantiation (from LangChain)
    return store[session_id]  # 🔑 Built-in: return keyword


'''
store = {}
    # memory visualization at this point:
    Global names table:
    store ──┐
            ↓
    Heap:
    0x1000: dict (empty)

# Below the function definition, nothing inside runs yet.
    Python creates a function object (bytecode + metadata) on the heap and binds it to the global name get_session_history.
    The function object stores code, defaults, annotations, and a reference to the global namespace.
    
get_session_history()
    Global names table:
    
    store ──→ 0x1000: dict
    get_session_history ──→ 0x1100: function object

Call get_session_history("HamzaGhaffar") (call begins)
    Python starts running the function body.
    A stack frame is pushed for this call. The frame stores local variables, instruction pointer, and a reference to the function object.

    The literal string "HamzaGhaffar" exists as a heap object (if not already interned) and the parameter name session_id in the frame points to that string object.
    
Call stack (top):
Frame #get_session_history:
    session_id -> 0x2000: "HamzaGhaffar"
    locals table...
Heap:
  0x2000: "HamzaGhaffar"

---------------------------------------------------------
if session_id not in store: (dict membership check)
Python performs a dict lookup: computes hash("HamzaGhaffar") and probes store’s hash table (heap object 0x1000).
Since store is empty, membership test returns True (not in store). This is a read-only operation on the dict’s internal buckets.
No new objects created; only CPU work and a read of dict metadata on the heap.

ChatMessageHistory() (instantiation)
The class constructor is called. A new object (instance) is allocated on the heap (e.g., 0x3000).

Its initializer typically sets internal attributes, e.g., self.messages = [] — so a new list object is also allocated on the heap (e.g., 0x3100) and assigned to the instance’s attribute.

Heap:
  0x3000: ChatMessageHistory instance
    .messages -> 0x3100: list (initially [])

store[session_id] = ChatMessageHistory() (assignment into dict)

The dict store receives a new entry: key points to the existing string object (0x2000) and the value points to the new ChatMessageHistory instance (0x3000).
The dict now holds references to the key and value; consequently the refcount for the instance increments because the dict holds a reference.
The temporary reference (returned by the constructor call) is assigned and then the temporary may go out of scope—dict’s reference keeps the object alive.

Heap:
  0x1000: dict (store)
    buckets: "HamzaGhaffar" -> 0x3000
  0x2000: "HamzaGhaffar"
  0x3000: ChatMessageHistory

return store[session_id] (value retrieval & return)

Caller locals:
  history -> 0x3000: ChatMessageHistory
Heap:
  0x1000: dict (store) : "HamzaGhaffar" -> 0x3000
  0x3000: ChatMessageHistory (refcount >= 2)
  0x3100: list (messages)



------------------------------------------------------------------------------

subsequent calls and garbage collection behavior
If you call again with "HamzaGhaffar", Python will reuse the same history instead of creating a new one. If references drop to zero, Python will eventually free the object.

After del store["chat1"] and del history:
Heap:
  0x3000: (refcount 0) → freed
  0x3100: list → refcount decremented, maybe freed



'''

# 📝 Define the prompt template with a system message and placeholder for conversation history
prompt = ChatPromptTemplate.from_messages(  # 🛠️ Custom: ChatPromptTemplate.from_messages (LangChain method)
    [
        ("system", "You are a helpful assistant. Answer all questions to the best of your ability."),  # 🛠️ Custom: Tuple with system message
        MessagesPlaceholder(variable_name="messages"),  # 🛠️ Custom: MessagesPlaceholder (from LangChain)
    ]
)  # This creates a prompt that includes the system instruction and the conversation messages

# ✂️ Define the message trimmer to manage conversation length and prevent token overflow
trimmer = trim_messages(  # 🛠️ Custom: trim_messages function call (from LangChain)
    max_tokens=600,  # 🛠️ Argument: max_tokens
    strategy="last",  # 🛠️ Argument: strategy
    token_counter=model,  # 🛠️ Argument: token_counter (uses model)
    include_system=True,  # 🛠️ Argument: include_system
    allow_partial=False,  # 🛠️ Argument: allow_partial
    start_on="human"  # 🛠️ Argument: start_on
)  # This trimmer will reduce the message list if it exceeds the token limit

# 🔗 Build the processing chain: trim messages -> pass to prompt -> invoke model
chain = (
    RunnablePassthrough.assign(messages=itemgetter("messages") | trimmer)  # 🛠️ Custom: RunnablePassthrough.assign with itemgetter and trimmer (LangChain/operator)
    | prompt  # 🛠️ Pipe: To prompt (LangChain runnable)
    | model  # 🛠️ Pipe: To model (LangChain runnable)
)  # This creates a runnable chain that processes inputs step-by-step

# 📜 Wrap the chain with message history management
with_message_history = RunnableWithMessageHistory(  # 🛠️ Custom: RunnableWithMessageHistory instantiation (from LangChain)
    chain,  # 🛠️ Argument: The chain to wrap
    get_session_history,  # 🛠️ Argument: Function to retrieve session history (custom-defined)
    input_messages_key="messages"  # 🛠️ Argument: input_messages_key
)  # This automatically adds new messages to history and retrieves prior ones

# 🚀 Main function to run the chatbot app in a loop
def main():  # 🔑 Built-in: def keyword
    """
    Run the chatbot in a console loop, processing user inputs until 'exit' is entered.
    Uses a fixed session_id "chat3" as per the end goal flowchart.
    """
    session_id = "chat3"  # 🔑 Built-in: Variable assignment (basic syntax)
    config = {"configurable": {"session_id": session_id}}  # 🔑 Built-in: Dict creation
    
    print("Chatbot is ready! Type 'exit' to quit.")  # 🔑 Built-in: print() function
    
    while True:  # 🔑 Built-in: while keyword and True constant
        user_input = input("You: ")  # 🔑 Built-in: input() function
        if user_input.lower() == "exit":  # 🔑 Built-in: if keyword, == operator, str.lower() method
            print("Goodbye!")  # 🔑 Built-in: print()
            break  # 🔑 Built-in: break keyword
        
        # 📥 Create a HumanMessage from user input (Flow: [User Input] → New HumanMessage)
        human_message = HumanMessage(content=user_input)  # 🛠️ Custom: HumanMessage instantiation (from LangChain)
        
        # 🔄 Retrieve history for this session (Flow: get_session_history("chat3") → ChatMessageHistory(messages=[...previous...]))
        history = get_session_history(session_id)  # 🛠️ Custom: Call to custom function get_session_history
        
        # ➕ Add the new human message to history (Flow: + New HumanMessage)
        history.add_user_message(human_message)  # 🛠️ Custom: add_user_message method (from LangChain)
        
        # 📦 Prepare input for the chain: list of messages (history including new human message)
        input_data = {"messages": history.messages}  # 🔑 Built-in: Dict creation
        
        # ⚙️ Invoke the chain (Flow: Trim messages → Pass to ChatPromptTemplate → Prompt → Model → AIMessage)
        response = with_message_history.invoke(input_data, config=config)  # 🛠️ Custom: invoke method (from LangChain runnable)
        
        # 🖨️ Print the AI's response
        print(f"AI: {response.content}")  # 🔑 Built-in: print() with f-string (Python 3.6+)
        
        # 📤 Add the AI's response to history (Flow: history.add_ai_message() → store["chat3"] updated → persistent conversation)
        history.add_ai_message(response)  # 🛠️ Custom: add_ai_message method (from LangChain)
        
        # 🔄 Loop back for next input (The store[session_id] is now updated with the new messages)

# 🏁 Run the main function if this script is executed directly
if __name__ == "__main__":  # 🔑 Built-in: if keyword and __name__ check (idiomatic Python)
    main()  # 🛠️ Custom: Call to custom main function