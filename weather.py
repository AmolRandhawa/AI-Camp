from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()

def get_weather(city: str):
    """Get weather for a given city"""
    return {'weather': 'sunny', 'temperature': '25' }


# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Create agent with the model
agent = create_agent(
    model = llm,
    tools=[get_weather]
)
# response1 = llm.invoke("How is the weather in Rome?")

# just passing the string prompt will throw an error if not handled
response1 = agent.invoke(
    {"messages": [{'role': "user", 
                   'content': "How is the weather in Rome?"}]}
)

# print(response1.text)

# print last message from agent (the AI response)
print(response1['messages'][-1].text)