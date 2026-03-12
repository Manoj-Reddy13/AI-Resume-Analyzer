from flask import Flask, render_template, request
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Predefined skills list
skills_list = [
    "python","java","c++","machine learning","data analysis",
    "flask","django","sql","html","css","javascript",
    "docker","kubernetes","git","deep learning"
]

# Extract text from PDF
def extract_text(file):
    reader = PyPDF2.PdfReader(file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text.lower()

    return text


# Extract skills from resume
def extract_skills(text):

    found_skills = []

    for skill in skills_list:
        if skill in text:
            found_skills.append(skill)

    return found_skills


@app.route("/", methods=["GET","POST"])
def home():

    score = None
    skills = []

    if request.method == "POST":

        resume = request.files["resume"]
        jobdesc = request.form["jobdesc"].lower()

        resume_text = extract_text(resume)

        # detect skills
        skills = extract_skills(resume_text)

        # calculate similarity
        documents = [resume_text, jobdesc]

        tfidf = TfidfVectorizer().fit_transform(documents)

        similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])

        score = round(similarity[0][0] * 100, 2)

    return render_template("index.html", score=score, skills=skills)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)