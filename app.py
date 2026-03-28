import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import warnings

# --- Page Configuration ---
st.set_page_config(
    page_title="Reddit Recommender AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Theme / Styling ---
REDDIT_ORANGE = '#FF4500'
REDDIT_BLUE   = '#0079D3'
REDDIT_DARK   = '#1a1a1b'
REDDIT_BG     = '#0d1117'

plt.rcParams['figure.figsize']   = (12, 6)
plt.rcParams['axes.facecolor']   = REDDIT_DARK
plt.rcParams['figure.facecolor'] = REDDIT_BG
plt.rcParams['text.color']       = 'white'
plt.rcParams['axes.labelcolor']  = 'white'
plt.rcParams['xtick.color']      = 'white'
plt.rcParams['ytick.color']      = 'white'
plt.rcParams['axes.titlecolor']  = 'white'
plt.rcParams['axes.edgecolor']   = '#444444'

@st.cache_resource
def download_nltk_data():
    nltk.download('stopwords', quiet=True)

download_nltk_data()

# --- Data Generation Function ---
@st.cache_data
def generate_reddit_data(n_posts=2000, n_users=300, seed=42):
    np.random.seed(seed)

    subreddits = {
        'worldnews'    : ['war','politics','government','election','international','conflict','diplomacy','treaty'],
        'technology'   : ['ai','robots','coding','software','startup','cybersecurity','data','cloud','chip','gadget'],
        'science'      : ['biology','physics','climate','research','experiment','space','chemistry','genome','nasa'],
        'sports'       : ['football','cricket','basketball','tennis','olympics','championship','tournament','athlete'],
        'gaming'       : ['playstation','xbox','nintendo','rpg','fps','esports','twitch','indie','mmorpg','streamer'],
        'finance'      : ['stocks','crypto','bitcoin','investing','economy','market','inflation','recession','fed'],
        'health'       : ['medicine','mental','fitness','nutrition','vaccine','hospital','wellness','diet','therapy'],
        'entertainment': ['movies','music','celebrity','netflix','hollywood','awards','trailer','series','concert'],
    }

    templates = [
        "{sub} update: Major {t1} development shakes {t2}",
        "New study reveals surprising link between {t1} and {t2}",
        "Why {t1} is changing the future of {t2}",
        "Inside the {t1} crisis: what you need to know about {t2}",
        "Top experts weigh in on {t1} and its impact on {t2}",
        "{t1} gets a massive upgrade — here is what changed for {t2}",
        "The untold story of {t1}: a deep dive into {t2}",
        "Breaking: {t1} announces major shift in {t2} strategy",
    ]

    sub_keys = list(subreddits.keys())
    posts    = []

    for i in range(n_posts):
        sub   = np.random.choice(sub_keys)
        words = subreddits[sub]
        tags  = list(np.random.choice(words, size=4, replace=False))
        tmpl  = np.random.choice(templates)
        title = tmpl.format(sub=sub, t1=tags[0], t2=tags[1])
        body  = (f"This post discusses {tags[0]} and {tags[1]} in the context of {sub}. "
                 f"Related topics include {tags[2]} and {tags[3]}. "
                 f"Community members are talking about {sub} news on {tags[0]}.")
        upvotes  = int(np.random.lognormal(mean=5.0, sigma=1.8))
        comments = int(np.random.lognormal(mean=3.0, sigma=1.4))
        score    = round((upvotes * 0.7 + comments * 0.3) / max(upvotes, 1), 4)
        posts.append({
            'post_id'     : f'post_{i+1:04d}',
            'subreddit'   : sub,
            'title'       : title,
            'body'        : body,
            'tags'        : ' '.join(tags),
            'upvotes'     : upvotes,
            'comments'    : comments,
            'upvote_ratio': round(float(np.random.uniform(0.6, 1.0)), 2),
            'score'       : score,
        })

    return pd.DataFrame(posts)

# --- Preprocessing Function ---
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    stop_words = set(stopwords.words('english'))
    ps = PorterStemmer()
    words = [ps.stem(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

# --- Sidebar Inputs ---
st.sidebar.title("Configuration")
st.sidebar.markdown("---")
n_posts = st.sidebar.slider("Number of Posts", 100, 5000, 2000)
st.sidebar.markdown(f"**Current Dataset:** {n_posts} posts")

# --- Main App Interface ---
st.title("🤖 Reddit Recommendation AI")
st.markdown("Discover the most relevant content across various subreddits using advanced NLP.")

posts_df = generate_reddit_data(n_posts=n_posts)

tab1, tab2, tab3 = st.tabs(["📊 Exploratory Data Analysis", "🧠 Content-Based Recommender", "🗂 Raw Data"])

# --- TAB 1: EDA ---
with tab1:
    st.header("Dataset Insights")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Posts", len(posts_df))
    col2.metric("Avg Upvotes", int(posts_df['upvotes'].mean()))
    col3.metric("Avg Comments", int(posts_df['comments'].mean()))
    
    st.markdown("---")
    
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Subreddit Distribution")
        fig, ax = plt.subplots()
        sns.countplot(data=posts_df, y='subreddit', palette='viridis', ax=ax)
        st.pyplot(fig)
        
    with c2:
        st.subheader("Tags WordCloud")
        all_tags = " ".join(posts_df['tags'])
        wc = WordCloud(background_color=REDDIT_DARK, width=800, height=400).generate(all_tags)
        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)

    st.subheader("Upvotes vs Comments")
    fig, ax = plt.subplots()
    sns.scatterplot(data=posts_df, x='upvotes', y='comments', hue='subreddit', alpha=0.6, ax=ax)
    st.pyplot(fig)

# --- TAB 2: Recommender ---
with tab2:
    st.header("Find Similar Posts")
    
    # Preprocess content for TF-IDF
    with st.spinner("Processing text and building similarity engine..."):
        posts_df['combined_features'] = posts_df['tags'] + " " + posts_df['title'] + " " + posts_df['body']
        posts_df['cleaned_features'] = posts_df['combined_features'].apply(clean_text)
        
        tfidf = TfidfVectorizer()
        tfidf_matrix = tfidf.fit_transform(posts_df['cleaned_features'])
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # User selection
    post_titles = posts_df['title'].tolist()
    selected_title = st.selectbox("Search and Select a Reddit Post:", post_titles)
    
    if selected_title:
        # Get index
        idx = posts_df[posts_df['title'] == selected_title].index[0]
        
        # Original post display
        st.info(f"**Original Post:**\n\n{posts_df.iloc[idx]['body']}")
        
        st.markdown("### Top 5 Recommendations")
        
        # Calculate similarity
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:6] # Top 5 excluding self
        
        for i, score in sim_scores:
            rec = posts_df.iloc[i]
            with st.container():
                st.markdown(f"#### [{rec['subreddit']}] {rec['title']}")
                st.write(rec['body'])
                c1, c2, c3, c4 = st.columns(4)
                c1.write(f"📈 **Score:** {rec['score']}")
                c2.write(f"👍 **Upvotes:** {rec['upvotes']}")
                c3.write(f"💬 **Comments:** {rec['comments']}")
                c3.write(f"🎯 **Similarity:** {round(score * 100, 2)}%")
                st.markdown("---")

# --- TAB 3: Raw Data ---
with tab3:
    st.header("Search the Dataset")
    search_query = st.text_input("Filter by Keyword (Title or Body):")
    
    if search_query:
        filtered_df = posts_df[posts_df['title'].str.contains(search_query, case=False) | 
                               posts_df['body'].str.contains(search_query, case=False)]
    else:
        filtered_df = posts_df
        
    st.dataframe(filtered_df, use_container_width=True)

# --- Footer ---
st.markdown("---")
st.caption("Powered by TF-IDF & Cosine Similarity | Reddit Recommender Prototype")
