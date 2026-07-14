# from langchain_huggingface import HuggingFaceEmbeddings

# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# texts = [
#     "Hello this is Ashutosh Mishra",
#     "Hello your name is YouTube",
#     "And you all are very beautiful"
# ]

# vectors = embeddings.embed_documents(texts)

# print(vectors)
# print("Number of Documents:", len(vectors))
# print("Embedding Dimension:", len(vectors[0]))









from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "Hello this is Ashutosh Mishra",
    "Hello your name is YouTube",
    "And you all are very beautiful"
]

vectors = embeddings.embed_documents(texts)

print(vectors)
print("Number of Documents:", len(vectors))
print("Embedding Dimension:", len(vectors[0]))