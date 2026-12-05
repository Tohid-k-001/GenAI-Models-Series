from dotenv import load_dotenv

load_dotenv()

texts = [
    "You are going to learn GEN-AI and become a master in it.",
    "Hello! How are you doing today?",
    "The weather is nice and sunny outside.",
    "I love to read books and learn new things."
]

from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=64
)

vector = embeddings.embed_query("You are going to learn GEN-AI and become a master in it.")
print(vector)

vector = embeddings.embed_documents(texts)
print(len(vector), vector[:5])

