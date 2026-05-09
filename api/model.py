import string
import re
import time
import math
from collections import Counter
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data silently
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('wordnet', quiet=True)

# ─── Curated skill/technology keywords ───
TECH_SKILLS = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "ruby", "go",
    "rust", "swift", "kotlin", "php", "scala", "r", "matlab", "perl", "dart",
    "html", "css", "sass", "less", "sql", "nosql", "graphql", "bash", "shell",
    # Frameworks & Libraries
    "react", "angular", "vue", "svelte", "next.js", "nuxt", "express", "django",
    "flask", "fastapi", "spring", "spring boot", "rails", "laravel", "asp.net",
    "node.js", "nodejs", ".net", "jquery", "bootstrap", "tailwind", "material ui",
    # Data / ML / AI
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas", "numpy",
    "matplotlib", "seaborn", "opencv", "nltk", "spacy", "huggingface", "transformers",
    "machine learning", "deep learning", "natural language processing", "nlp",
    "computer vision", "data science", "data analysis", "data engineering",
    "artificial intelligence", "neural networks", "reinforcement learning",
    # Cloud & DevOps
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "jenkins",
    "terraform", "ansible", "ci/cd", "git", "github", "gitlab", "bitbucket",
    "linux", "unix", "nginx", "apache",
    # Databases
    "mysql", "postgresql", "mongodb", "redis", "elasticsearch", "cassandra",
    "dynamodb", "firebase", "sqlite", "oracle", "sql server", "mariadb",
    # Tools & Concepts
    "rest", "restful", "api", "microservices", "agile", "scrum", "kanban",
    "jira", "confluence", "figma", "photoshop", "illustrator",
    "unit testing", "integration testing", "tdd", "bdd",
    "oauth", "jwt", "authentication", "authorization",
    # Soft skills
    "leadership", "communication", "teamwork", "problem solving",
    "project management", "time management", "critical thinking",
    "collaboration", "presentation", "mentoring",
}

EDUCATION_LEVELS = {
    "phd": 5, "ph.d": 5, "doctorate": 5, "doctoral": 5,
    "master": 4, "masters": 4, "m.s.": 4, "m.sc": 4, "mba": 4, "m.tech": 4,
    "bachelor": 3, "bachelors": 3, "b.s.": 3, "b.sc": 3, "b.tech": 3, "b.e.": 3,
    "associate": 2, "diploma": 2,
    "high school": 1, "secondary": 1, "ged": 1,
}


def preprocess_text(text):
    """Use NLTK for lemmatization and stop word removal."""
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Tokenize and clean
    tokens = word_tokenize(text.lower())
    cleaned_tokens = [
        lemmatizer.lemmatize(token) for token in tokens
        if token.isalnum() and token not in stop_words and len(token) > 1
    ]
    return " ".join(cleaned_tokens)


def extract_skills(text):
    """Extract recognized skills from text."""
    text_lower = text.lower()
    found_skills = set()

    for skill in TECH_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found_skills.add(skill)

    return sorted(found_skills)


def detect_experience_years(text):
    """Parse years of experience from resume text."""
    patterns = [
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)',
        r'(?:experience|exp)\s*(?:of)?\s*(\d+)\+?\s*(?:years?|yrs?)',
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:in|of|working)',
    ]
    max_years = 0
    for pattern in patterns:
        matches = re.findall(pattern, text.lower())
        for match in matches:
            years = int(match)
            if years < 50:  # sanity check
                max_years = max(max_years, years)
    return max_years


def detect_education(text):
    """Detect highest education level."""
    text_lower = text.lower()
    max_level = 0
    detected = "Not detected"

    for keyword, level in EDUCATION_LEVELS.items():
        if keyword in text_lower and level > max_level:
            max_level = level
            detected = keyword.title()

    level_names = {0: "Not detected", 1: "High School", 2: "Associate/Diploma",
                   3: "Bachelor's", 4: "Master's", 5: "PhD/Doctorate"}
    return {"level": max_level, "degree": level_names.get(max_level, detected)}


def extract_keywords_from_job(job_desc):
    """Extract important keywords from job description using NLTK."""
    tokens = word_tokenize(job_desc.lower())
    stop_words = set(stopwords.words('english'))
    
    # Filter stopwords and short tokens
    filtered_tokens = [t for t in tokens if t.isalnum() and t not in stop_words and len(t) > 2]
    
    # POS Tagging
    tagged = nltk.pos_tag(filtered_tokens)
    
    lemmatizer = WordNetLemmatizer()
    keywords = set()
    for word, tag in tagged:
        if tag.startswith('NN') or tag.startswith('JJ') or tag.startswith('VB'):
            keywords.add(lemmatizer.lemmatize(word))
            
    return sorted(keywords)


def calculate_keyword_match(job_keywords, resume_text):
    """Calculate which job keywords appear in the resume."""
    resume_lower = resume_text.lower()
    matched = []
    missing = []

    for kw in job_keywords:
        if kw.lower() in resume_lower:
            matched.append(kw)
        else:
            missing.append(kw)

    return matched, missing


def get_recommendation(overall_score):
    """Classify the resume match quality."""
    if overall_score >= 0.75:
        return {"label": "Strong Match", "color": "#10b981", "emoji": "🟢"}
    elif overall_score >= 0.55:
        return {"label": "Good Match", "color": "#3b82f6", "emoji": "🔵"}
    elif overall_score >= 0.35:
        return {"label": "Moderate Match", "color": "#f59e0b", "emoji": "🟡"}
    else:
        return {"label": "Weak Match", "color": "#ef4444", "emoji": "🔴"}


# ─── Custom Pure-Python TF-IDF Implementation ───

def get_tokens_and_bigrams(text):
    tokens = text.split()
    bigrams = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens)-1)]
    return tokens + bigrams

def compute_tf(text):
    tokens = get_tokens_and_bigrams(text)
    tf_dict = Counter(tokens)
    for word in tf_dict:
        tf_dict[word] = 1 + math.log(tf_dict[word]) # Sublinear TF
    return tf_dict

def compute_idf(documents):
    n = len(documents)
    idf_dict = {}
    all_tokens_lists = [set(get_tokens_and_bigrams(doc)) for doc in documents]
    all_unique_tokens = set([token for doc in all_tokens_lists for token in doc])
    
    for token in all_unique_tokens:
        count = sum(1 for doc_tokens in all_tokens_lists if token in doc_tokens)
        idf_dict[token] = math.log((1 + n) / (1 + count)) + 1 # scikit-learn smooth_idf style
    return idf_dict

def get_tfidf_vector(tf, idf, vocab):
    vector = []
    for word in vocab:
        vector.append(tf.get(word, 0) * idf.get(word, 0))
    # Normalize (L2)
    norm = math.sqrt(sum(v*v for v in vector))
    if norm > 0:
        vector = [v/norm for v in vector]
    return vector

def cosine_similarity_vectors(v1, v2):
    return sum(a*b for a, b in zip(v1, v2))


def rank_resumes(job_desc, resumes, resume_names=None):
    """Main ranking function with lightweight NLP analysis."""
    start_time = time.time()

    if resume_names is None:
        resume_names = [f"Resume {i+1}" for i in range(len(resumes))]

    # Preprocess texts
    job_processed = preprocess_text(job_desc)
    resumes_processed = [preprocess_text(r) for r in resumes]

    # Calculate Custom TF-IDF vectors
    all_docs = [job_processed] + resumes_processed
    idf_dict = compute_idf(all_docs)
    vocab = sorted(list(idf_dict.keys()))
    
    job_tf = compute_tf(job_processed)
    job_vector = get_tfidf_vector(job_tf, idf_dict, vocab)

    # Extract job keywords
    job_keywords = extract_keywords_from_job(job_desc)
    job_skills = extract_skills(job_desc)

    results = []
    for i in range(len(resumes)):
        resume_text = resumes[i]

        # 1. Custom TF-IDF cosine similarity
        resume_tf = compute_tf(resumes_processed[i])
        resume_vector = get_tfidf_vector(resume_tf, idf_dict, vocab)
        tfidf_score = cosine_similarity_vectors(job_vector, resume_vector)

        # 2. Skills analysis
        resume_skills = extract_skills(resume_text)
        if job_skills:
            matched_skills = [s for s in resume_skills if s in job_skills]
            skills_score = len(matched_skills) / len(job_skills)
        else:
            matched_skills = resume_skills
            skills_score = min(len(resume_skills) / 10, 1.0) if resume_skills else 0

        # 3. Experience detection
        experience_years = detect_experience_years(resume_text)

        # 4. Education detection
        education = detect_education(resume_text)

        # 5. Keyword matching
        matched_kw, missing_kw = calculate_keyword_match(job_keywords, resume_text)
        keyword_score = len(matched_kw) / len(job_keywords) if job_keywords else 0

        # 6. Weighted overall score
        overall_score = (
            tfidf_score * 0.35 +
            skills_score * 0.30 +
            keyword_score * 0.25 +
            min(education["level"] / 5, 1.0) * 0.10
        )

        # 7. Recommendation
        recommendation = get_recommendation(overall_score)

        results.append({
            "name": resume_names[i] if i < len(resume_names) else f"Resume {i+1}",
            "resume_preview": resume_text[:300] + ("..." if len(resume_text) > 300 else ""),
            "overall_score": round(float(overall_score), 3),
            "scores": {
                "tfidf_similarity": round(float(tfidf_score), 3),
                "skills_match": round(float(skills_score), 3),
                "keyword_match": round(float(keyword_score), 3),
                "education_score": round(float(education["level"] / 5), 3),
            },
            "skills": {
                "found": resume_skills,
                "matched_with_job": matched_skills if job_skills else [],
                "job_requires": job_skills,
            },
            "experience_years": experience_years,
            "education": education,
            "keywords": {
                "matched": matched_kw[:20],
                "missing": missing_kw[:15],
            },
            "recommendation": recommendation,
        })

    # Sort by overall score descending
    results.sort(key=lambda x: x["overall_score"], reverse=True)

    # Add rank
    for i, r in enumerate(results):
        r["rank"] = i + 1

    processing_time = round(time.time() - start_time, 3)

    return {
        "results": results,
        "metadata": {
            "total_resumes": len(resumes),
            "processing_time_seconds": processing_time,
            "job_skills_detected": job_skills,
            "job_keywords_count": len(job_keywords),
            "model_info": "TF-IDF (Custom) + NLTK (Lightweight Vercel Mode)"
        }
    }
