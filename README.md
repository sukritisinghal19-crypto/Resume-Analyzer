# Resume Job Match Scorer

A web application built with Streamlit that evaluates how well a resume matches a given job description. The application extracts text from PDF resumes, preprocesses the content, and calculates a similarity score using TF-IDF vectorization and Cosine Similarity.

## Overview

Recruiters often compare resumes against job descriptions to identify candidates with relevant skills and experience. This project automates that comparison by analyzing the textual similarity between a resume and a job description, providing users with an estimated match score and actionable feedback.

## Features

* Upload resumes in PDF format.
* Paste any job description for comparison.
* Automatic text extraction from PDF documents.
* Text preprocessing and stopword removal.
* Resume-to-job similarity analysis using TF-IDF and Cosine Similarity.
* Visual representation of the match score.
* Recommendations based on the calculated similarity.

## Tech Stack

| Category               | Technologies       |
| ---------------------- | ------------------ |
| Language               | Python             |
| Framework              | Streamlit          |
| Machine Learning / NLP | Scikit-learn, NLTK |
| PDF Processing         | PyPDF2             |
| Visualization          | Matplotlib         |

## Project Structure

```text
resume-job-match-scorer/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/resume-job-match-scorer.git
```

Navigate to the project directory:

```bash
cd resume-job-match-scorer
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Launch the Streamlit application:

```bash
streamlit run app.py
```

The application will open automatically in your default web browser.

## How It Works

1. Upload a resume in PDF format.
2. Enter a job description.
3. The application extracts text from the uploaded resume.
4. Both documents are cleaned and preprocessed.
5. TF-IDF vectorization converts the text into numerical feature vectors.
6. Cosine Similarity measures the similarity between the resume and the job description.
7. The application displays the similarity score along with feedback based on the result.

## Methodology

This project follows a straightforward Natural Language Processing workflow:

* PDF text extraction
* Text normalization
* Stopword removal
* TF-IDF feature extraction
* Cosine Similarity computation
* Match score visualization

**Note:** This project uses TF-IDF vectorization and Cosine Similarity for document comparison. It does not train or use a supervised machine learning model.

## Future Enhancements

* ATS compatibility score
* Resume keyword extraction
* Missing skills identification
* Support for DOCX resumes
* Resume ranking against multiple job descriptions
* Semantic similarity using transformer-based language models
* AI-powered resume improvement suggestions




