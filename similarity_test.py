from sentence_transformers import SentenceTransformer, util
import numpy as np


def interpret_similarity(score):
    if score > 0.8:
        print("very close to the ideal answer")
    elif score > 0.5:
        print("somewhat relevant")
    else:
        print("off-topic or weak")


model = SentenceTransformer('all-mpnet-base-v2')

ideal_answer = "I would notify my manager, prioritize the fix, and clearly communicate the delay."
candidate_answer = "I would inform my manager and focus on solving the most important issue first."
candidate_answer_2 = "I would go for a walk and think about something else."

embeddings = model.encode([ideal_answer, candidate_answer], convert_to_tensor=True)
embeddings_2 = model.encode([ideal_answer, candidate_answer_2], convert_to_tensor=True)

similarity_score = util.cos_sim(embeddings[0], embeddings[1])
similarity_score_2 = util.cos_sim(embeddings_2[0], embeddings_2[1])

print(f"Semantic similarity score: {similarity_score.item():.4f}")
print(f"Semantic similarity score (2nd candidate): {similarity_score_2.item():.4f}")

interpret_similarity(similarity_score)
interpret_similarity(similarity_score_2)


