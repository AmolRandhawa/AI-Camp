from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

model = init_chat_model(model="gemini-3.5-flash-lite",
                         model_provider="google-genai",
                         api_key=GOOGLE_API_KEY)

# content could have came from different places like a webapp where you get user 
# input and send it to LLM via python, get a response and send it back to the user
with open('wood.txt') as f:
    wood = f.read()

# response.text gives you the string
# response gives you the object with the content property
# response.content
response = model.invoke(f"Which of these is best for furniture: {wood}")
print(response.text)