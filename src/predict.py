from preprocess import clean_text
from feature_engineering import compute_fit_score

def predict_fit_score(resume_text: str, job_text: str) -> float:
    """
    Full prediction pipeline:
    raw text -> cleaned text -> fit score
    """
    resume_clean = clean_text(resume_text)
    job_clean = clean_text(job_text)

    score, _ = compute_fit_score(resume_clean, job_clean)
    return score


if __name__ == "__main__":
    resume = "Python developer skilled in ML, Flask and SQL"
    job = "Hiring Python developer with machine learning and Flask experience"

    score = predict_fit_score(resume, job)
    print(f"Candidate Job Fit Score: {score}%")
