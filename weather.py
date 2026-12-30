from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()

# We write docstrings to help the agent to choose which function to run (agents are not deterministic)
def get_weather(city: str):
    """Get weather for a given city"""
    return {'weather': 'sunny', 'temperature': '25' }

def get_location():
    """Get user's current location. Use this when user asks about weather without specifying a city"""
    return "Rome, Italy"


# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Create agent with the model
agent = create_agent(
    model = llm,
    tools=[get_weather, get_location]
)
# response1 = llm.invoke("How is the weather in Rome?")

# just passing the string prompt will throw an error if not handled
response1 = agent.invoke(
    {"messages": [{'role': "user", 
                   'content': "How is the weather"}]}
)

# print(response1.text)

# print last message from agent (the AI response)
print(response1['messages'][-1].text)