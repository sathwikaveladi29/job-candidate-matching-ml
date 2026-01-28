from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def compute_fit_score(resume_text: str, job_text: str):
    """
    Converts resume and job description text into TF-IDF vectors
    and computes cosine similarity as a fit score (0-100).
    """
    vectorizer = TfidfVectorizer(stop_words="english")

    tfidf_matrix = vectorizer.fit_transform([resume_text, job_text])

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    fit_score = round(similarity * 100, 2)

    return fit_score, vectorizer
