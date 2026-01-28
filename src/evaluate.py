import pandas as pd
from preprocess import clean_text
from feature_engineering import compute_fit_score

def evaluate_batch(resume_path, job_path):
    resumes = pd.read_csv(resume_path)
    jobs = pd.read_csv(job_path)

    results = []

    for i in range(len(resumes)):
        resume_text = clean_text(resumes.iloc[i]["resume_text"])
        job_text = clean_text(jobs.iloc[i]["job_description"])

        score, _ = compute_fit_score(resume_text, job_text)

        results.append({
            "resume_id": resumes.iloc[i]["id"],
            "job_id": jobs.iloc[i]["id"],
            "fit_score": score
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    df = evaluate_batch("../data/resumes.csv", "../data/jobs.csv")
    print(df)
    df.to_csv("../results/evaluation.csv", index=False)
