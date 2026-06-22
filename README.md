# CareerLens

CareerLens is an AI-powered job recommendation system that suggests relevant job roles based on user input skills and job descriptions. It uses a hybrid machine learning approach combining TF-IDF and transformer-based embeddings for semantic matching.

---

## Overview

The system recommends jobs by analyzing textual similarity between user input and job descriptions. It combines:

- TF-IDF based lexical matching
- Sentence transformer embeddings for semantic understanding
- Weighted scoring for final ranking

---

![alt text](demo.png)

---

## Features

- Hybrid recommendation engine
- Semantic job matching using NLP
- REST API using FastAPI
- Interactive UI using Streamlit
- Modular ML pipeline

---

## Project Structure
```
job-recommender/
│
├── data/
│   └── jobs.csv
│
├── artifacts/
│   ├── tfidf_vectorizer.pkl
│   ├── tfidf_matrix.pkl
│   ├── job_embeddings.pkl
│   └── jobs.pkl
│
├── ml/
│   ├── preprocess.py
│   ├── tfidf_model.py
│   ├── bert_model.py
│   ├── hybrid.py
│   └── build.py
│
├── api/
│   └── main.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```
---

## Installation

### 1. Clone repository
```
git clone https://github.com/samoff04/CareerLens.git
cd CareerLens
```
### 2. Create virtual environment
```
python -m venv venv
venv\Scripts\activate
```
### 3. Install dependencies
```
pip install -r requirements.txt
```
---

## Running the Project

### Step 1: Train model
```
python ml/build.py
```
### Step 2: Start API
```
python -m uvicorn api.main:app --reload
```
### Step 3: Start UI
```
streamlit run app.py
```
---

## Example Inputs

- python backend developer fastapi sql
- data scientist machine learning python
- frontend react developer ui

---

## Tech Stack

- Python
- Scikit-learn
- Sentence Transformers
- FastAPI
- Streamlit
- Pandas
- NumPy

---

## Dataset

This project uses a dataset from Kaggle for training and evaluation.

Due to size constraints, the dataset is not included in this repository.

### Steps to use dataset:

1. Download dataset from Kaggle:
   https://www.kaggle.com/datasets/xxxx

2. Create folder:
   data/

3. Place CSV files inside:
   data/jobs.csv

4. Run preprocessing:
   python ml/build.py

---

## Future Improvements

- Resume parsing and matching
- Skill gap analysis
- Authentication system
- Cloud deployment
- FAISS vector search integration

---

## Author

Samarth Varshney