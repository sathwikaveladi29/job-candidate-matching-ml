# Job–Candidate Matching System using Machine Learning

## Objective
The goal of this project is to build a machine learning system that predicts how well a candidate’s resume matches a given job description. The system outputs a fit score between 0 and 100, helping recruiters quickly screen candidates.

---

## Project Structure
jobml/
│
├── data/
│ ├── resumes.csv
│ └── jobs.csv
│
├── src/
│ ├── preprocess.py
│ ├── feature_engineering.py
│ ├── predict.py
│ └── evaluate.py
│
├── api/
│ └── app.py
│
├── results/
│ └── evaluation.csv
│
├── requirements.txt
└── README.md


---

Approach
1. Text Preprocessing 
   Resume and job description text is cleaned by removing noise such as punctuation and converting text to lowercase.

2. Feature Engineering
   TF-IDF is used to convert text into numerical vectors. Cosine similarity measures how closely a resume matches a job description.

3. Prediction Pipeline 
   An end-to-end pipeline converts raw input text into a normalized fit score.

4. Batch Evaluation 
   Multiple resume–job pairs are evaluated and stored in a CSV file for analysis.

5. REST API 
   A Flask-based API exposes the prediction logic for real-time usage.

---

 Technologies Used
- Python
- Scikit-learn
- Pandas
- Flask
- TF-IDF & Cosine Similarity

---

 How to Run

 Install dependencies


pip install -r requirements.txt


 Run single prediction


python src/predict.py


 Run batch evaluation


python src/evaluate.py


 Run API


python api/app.py


---

 Sample API Request


POST /predict
{
"resume": "Python developer with ML and Flask experience",
"job": "Hiring Python developer with machine learning background"
}


 Sample Response


{
"fit_score": 34.46,
"verdict": "Low Match"
}


---

## Conclusion
This project demonstrates how natural language processing and machine learning can be applied to automate candidate screening. The solution is modular, explainable, and easily extensible for real-world recruitment systems.
