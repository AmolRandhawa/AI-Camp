from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import create_agent
import os
import requests

load_dotenv()

# We write docstrings to help the agent to choose which function to run (agents are not deterministic)
def get_weather(city: str):
    """Get weather for a given city"""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        'units': 'metric'
    }
    response = requests.get(base_url, params=params)
    data = response.json()
    return data

def get_location():
    """Get user's current location. Use this when user asks about weather without specifying a city"""
    # header mimics a browser so API returns correct data
    response = requests.get("https://ipapi.co/json/", headers = {'User-agent': 'your-bot 0.1'})
    data = response.json()
    city = data['city']
    country = data.get('country_name')
    return f"{city}, {country}"


# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# specify the role of the agent
system_prompt="""
You are a weather assistant.
YOUR WORKFLOW:
1. If the user asks about weather WITHOUT specifying a location, you MUST:
    - First call get_location() to find their location
    - Then call get_weather(city) with that location

2. If the user provides a city, call get_weather(city) directly.

3. Use your knowledge to determine which temperature unit is standard for the given location. 
If location uses Farenheit, return temperature in F, else use Celcius.

4. Present the weather information including temperature, condition, wind speed, feels like, and any other relevant details.
"""

# Create agent with the model
agent = create_agent(
    model = llm,
    tools=[get_weather, get_location],
    system_prompt=system_prompt
)

if __name__ == "__main__":
    user_query = input("Enter your query: ")
    # response1 = llm.invoke("How is the weather in Rome?")

    # just passing the string prompt will throw an error if not handled
    response1 = agent.invoke(
        {"messages": [{'role': "user", 
                    'content': user_query}]}
    )

    # print(response1.text)

    # print last message from agent (the AI response)
    print(response1['messages'][-1].text)