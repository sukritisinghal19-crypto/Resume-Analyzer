import streamlit as st
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK resources
nltk.download("punkt")
nltk.download("stopwords")

# ---------------- Page Setup ----------------

st.set_page_config(
    page_title="Resume Job Match Scorer",
    page_icon="📊",
    layout="wide"
)

st.title("📄 Resume Job Match Scorer")

st.markdown("""
Upload your **Resume (PDF)** and paste a **Job Description** to see how well they match.

This tool uses **TF-IDF + Cosine Similarity** to analyze your resume against job requirements.
""")

# ---------------- Sidebar ----------------

with st.sidebar:
    st.header("About")
    st.info("""
This tool helps you to:

- Measure how your resume matches a job description.
- Identify important job keywords.
- Improve your resume based on missing terms.
""")

    st.header("How it Works")
    st.write("""
1. Upload your Resume (PDF)
2. Paste a Job Description
3. Click **Analyze Match**
4. View your match score
""")

# ---------------- Helper Functions ----------------

def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""

        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text

        return text

    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text):
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(text)

    filtered_words = [word for word in words if word not in stop_words]

    return " ".join(filtered_words)


def calculate_similarity(resume_text, job_description):

    resume_processed = remove_stopwords(clean_text(resume_text))
    job_processed = remove_stopwords(clean_text(job_description))

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        [resume_processed, job_processed]
    )

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    score = round(similarity * 100, 2)

    return score, resume_processed, job_processed


# ---------------- Main App ----------------

def main():

    uploaded_file = st.file_uploader(
        "Upload your Resume (PDF)",
        type=["pdf"]
    )

    job_description = st.text_area(
        "Paste the Job Description",
        height=200
    )

    analyze = st.button("Analyze Match")

    if analyze:

        if not uploaded_file:
            st.warning("Please upload your resume.")
            return

        if not job_description.strip():
            st.warning("Please paste the job description.")
            return

        with st.spinner("Analyzing your resume..."):

            resume_text = extract_text_from_pdf(uploaded_file)

            if not resume_text:
                st.error("Could not extract text from the PDF.")
                return

            score, resume_processed, job_processed = calculate_similarity(
                resume_text,
                job_description
            )

            # Results
            st.subheader("📊 Results")

            st.metric("Match Score", f"{score:.2f}%")

            # Progress Bar
            st.progress(int(score))

            # Chart
            fig, ax = plt.subplots(figsize=(8, 1))

            if score < 40:
                color = "red"
            elif score < 70:
                color = "orange"
            else:
                color = "green"

            ax.barh([0], [score], color=color)

            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel("Match Percentage")
            ax.set_title("Resume vs Job Description")

            st.pyplot(fig)

            # Suggestions
            if score < 40:
                st.error(
                    "Low Match! Consider adding more relevant skills and experience."
                )

            elif score < 70:
                st.warning(
                    "Moderate Match! Try highlighting more relevant skills."
                )

            else:
                st.success(
                    "Excellent! Your resume matches the job description well."
                )

            # Processed Text
            with st.expander("Processed Resume Text"):
                st.write(resume_processed)

            with st.expander("Processed Job Description"):
                st.write(job_processed)


# ---------------- Run App ----------------

if __name__ == "__main__":
    main()