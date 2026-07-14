# from dotenv import load_dotenv
# from langchain_groq import ChatGroq

# load_dotenv()

# model = ChatGroq(
#     model="llama-3.3-70b-versatile"
# )

# response = model.invoke("What is Generative AI?")

# print(response.content)





# from dotenv import load_dotenv
# from langchain_groq import ChatGroq

# load_dotenv()

# model = ChatGroq(
#     model="llama-3.3-70b-versatile"
# )

# response = model.invoke("What ia poem in AI?")

# print(response.content)





from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI

model = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0,
    max_tokens=20
)

response = model.invoke("Write a poem on AI")

print(response.content)