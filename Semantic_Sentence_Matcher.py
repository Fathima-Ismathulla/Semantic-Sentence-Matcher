
import numpy as np
from sentence_transformers import SentenceTransformer

#
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# =====================================
# STEP 1: CREATE DATASET
# =====================================

sentences = [
    # Programming (6)
    "Python is a popular programming language.",
    "Java is widely used for enterprise applications.",
    "HTML and CSS are used to build websites.",
    "SQL helps developers manage databases.",
    "Software development requires problem-solving skills.",
    "JavaScript makes websites interactive.",
    "Python is used for programming.",

    # AI (6)
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks.",
    "Natural language processing helps computers understand human language.",
    "Artificial intelligence can automate many tasks.",
    "Computer vision enables machines to recognize images.",
    "Chatbots can communicate with people using language models.",
    "I want to learn artificial intelligence",

    # Education (6)
    "Online learning provides flexible education.",
    "Students attend universities to gain knowledge.",
    "Reading books improves vocabulary and communication.",
    "Mathematics develops analytical thinking.",
    "Teachers help students understand difficult concepts.",
    "Learning new skills improves career opportunities.",

    # Business (6)
    "Marketing helps companies attract customers.",
    "Financial management controls business expenses.",
    "Entrepreneurship involves creating new businesses.",
    "Customer satisfaction improves brand loyalty.",
    "Business analytics helps organizations make decisions.",
    "E-commerce allows companies to sell products online.",

    # Travel (6)
    "Japan is a popular tourist destination.",
    "Travelling allows people to explore new cultures.",
    "Airlines provide transportation between countries.",
    "Hotels provide accommodation for travellers.",
    "Tourism contributes to economic development.",
    "People visit beaches to enjoy their holidays.",
    "I want to travel to Japan."
]

categories = [
    "Programming", "Programming", "Programming",
    "Programming", "Programming", "Programming",

    "AI", "AI", "AI", "AI", "AI", "AI",

    "Education", "Education", "Education",
    "Education", "Education", "Education",

    "Business", "Business", "Business",
    "Business", "Business", "Business",

    "Travel", "Travel", "Travel",
    "Travel", "Travel", "Travel"
]

print("Total sentences:", len(sentences))


# =====================================
# STEP 2: GENERATE EMBEDDINGS
# =====================================

print("\nGenerating sentence embeddings...")

embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

print("Embedding shape:", embeddings.shape)


# =====================================
# STEP 3: STORE EMBEDDINGS
# =====================================

np.savez(
    "sentence_embeddings.npz",
    sentences=np.array(sentences),
    embeddings=embeddings,
    categories=np.array(categories)
)

print("\nEmbeddings successfully stored!")

#
data = np.load("sentence_embeddings.npz")

stored_sentences = data["sentences"]

stored_embeddings = data["embeddings"]

stored_categories = data["categories"]

print("Stored embeddings loaded successfully!")


# 
query = input("\nEnter your search query: ")


# =====================================
# STEP 4: GENERATE QUERY EMBEDDING
# =====================================

query_embedding = model.encode(
    query,
    normalize_embeddings=True
)


# =====================================
# STEP 5: CALCULATE COSINE SIMILARITY
# =====================================

similarity_scores = np.dot(
    stored_embeddings,
    query_embedding
)


# =====================================
# STEP 6: RANK RESULTS
# =====================================

ranked_indices = np.argsort(
    similarity_scores
)[::-1]


# =====================================
# STEP 7: DISPLAY TOP 5 RESULTS
# =====================================

print("\n========== TOP 5 MATCHES ==========")

for rank, index in enumerate(ranked_indices[:5], start=1):

    print(f"\nRank: {rank}")

    print("Category:", stored_categories[index])

    print("Sentence:", stored_sentences[index])

    print(
        "Similarity Score:",
        round(float(similarity_scores[index]), 4)
    )

print("\nSearch completed successfully!")
