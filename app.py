import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Movie Recommendation System", layout="wide")

# -------------------- STYLING --------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: radial-gradient(circle at 20% 20%, #1f1f2e, #0f1115);
}

/* Title */
.title {
    font-size: 50px;
    font-weight: bold;
    text-align: center;
    color: #ff4b4b;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #bbbbbb;
    margin-bottom: 25px;
}

/* Label */
label {
    color: #ffffff !important;
    font-weight: 500;
}

/* Input box */
div[data-baseweb="input"] input {
    background-color: #1c1f26 !important;
    color: #ffffff !important;
    border: 1px solid #ff4b4b !important;
    border-radius: 10px !important;
}

/* FIX PLACEHOLDER TEXT */
div[data-baseweb="input"] input::placeholder {
    color: #cccccc !important;
    opacity: 1 !important;
}

/* Movie card */
.card {
    background-color: #1c1f26;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    color: white;
    transition: 0.3s;
}

.card:hover {
    transform: scale(1.05);
    background-color: #2a2f38;
}

/* Remove sidebar */
section[data-testid="stSidebar"] {
    display: none;
}

</style>
""", unsafe_allow_html=True)

# -------------------- TITLE --------------------
st.markdown('<div class="title">🎬 Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Find similar movies instantly</div>', unsafe_allow_html=True)

st.write("---")

# -------------------- LOAD DATA --------------------
@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")
    df = df.fillna("")
    return df

data = load_data()

# -------------------- FEATURES --------------------
data['features'] = data['genre'] + " " + data['description']

# -------------------- MODEL --------------------
cv = CountVectorizer(stop_words='english')
matrix = cv.fit_transform(data['features'])
similarity = cosine_similarity(matrix)

# -------------------- RECOMMEND FUNCTION --------------------
def recommend(movie_name):
    matches = data[data['movie'].str.contains(movie_name, case=False, na=False)]
    if matches.empty:
        return []
    movie_index = matches.index[0]
    scores = list(enumerate(similarity[movie_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [data.iloc[i[0]]['movie'] for i in scores[1:13]]

# -------------------- INPUT --------------------
movie_name = st.text_input("🔍 Enter movie name")

# -------------------- OUTPUT --------------------
if movie_name:
    results = recommend(movie_name)

    if not results:
        st.error("Movie not found 😢")
    else:
        st.subheader("🎯 Recommended Movies")

        for i in range(0, len(results), 4):
            row = results[i:i+4]
            cols = st.columns(4)

            for j, movie in enumerate(row):
                with cols[j]:
                    st.markdown(
                        f'<div class="card">🎬<br><b>{movie}</b></div>',
                        unsafe_allow_html=True
                    )