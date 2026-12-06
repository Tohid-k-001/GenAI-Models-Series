from dotenv import load_dotenv

load_dotenv()

# I have to fix the MistralAI api key billing session


from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
# llm = HuggingFaceEndpoint(
#     repo_id="mistralai/Mistral-7B-Instruct-v0.3",
#     task="text-generation",
#     max_new_tokens=512,
# )

# model = ChatHuggingFace(llm=llm)
# response = model.invoke("give me a paragraph on machine")
# print(response.content)


from langchain_groq import ChatGroq
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
response = model.invoke("give me a paragraph on machine")
print(response.content)