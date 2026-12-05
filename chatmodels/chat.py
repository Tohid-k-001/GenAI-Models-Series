from dotenv import load_dotenv

load_dotenv()


import groq
from langchain_groq import ChatGroq
model = ChatGroq(model = "openai/gpt-oss-120b")
response = model.invoke("give me a paragraph on machine")
print(response.content)

# chatmodels
# from langchain.chat_models import init_chat_model
# model = init_chat_model("gpt-5")
# response = model.invoke("give me a paragraph on machine")
# print(response.content)


# from langchain.chat_models import init_chat_model
# model = init_chat_model("google_genai:gemini-2.5-flash-lite")
# response = model.invoke("give me a paragraph on machine")
# print(response.content)

