import re
import string

import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")


DEVELOPER_NAME = "Mayank Singh (Developer)"
STUDENT_ID = "CA/DE1/3358"
INTERNSHIP = "Artificial Intelligence Internship"
SPONSOR = "Code Alpha"
FAQS = [
    {
        "question": "What is this chatbot about?",
        "answer": "This chatbot answers frequently asked questions related to an AI-based FAQ system project."
    },
    {
        "question": "Who developed this chatbot?",
        "answer": f"This chatbot was developed by {DEVELOPER_NAME}, Student ID {STUDENT_ID}, under the {INTERNSHIP} sponsored by {SPONSOR}."
    },
    {
        "question": "What technologies are used in this chatbot?",
        "answer": "This chatbot uses Python, NLTK for NLP preprocessing, and scikit-learn TF-IDF with cosine similarity for matching user questions to FAQs."
    },
    {
        "question": "How does the chatbot find the best answer?",
        "answer": "The chatbot converts all FAQ questions and the user query into TF-IDF vectors and uses cosine similarity to find the most similar FAQ. It then returns the answer of that FAQ."
    },
    {
        "question": "Can this chatbot be improved?",
        "answer": "Yes, this chatbot can be improved using advanced NLP models, a larger FAQ dataset, and a graphical or web-based user interface."
    },
    {
        "question": "How do I exit the chatbot?",
        "answer": "You can exit the chatbot at any time by typing 'exit', 'quit', or 'bye'."
    },
    {
        "question": "What is cosine similarity?",
        "answer": "Cosine similarity is a measure of similarity between two vectors. In this project, it measures how similar the user question is to each FAQ question."
    },
    {
        "question": "What is TF-IDF?",
        "answer": "TF-IDF stands for Term Frequency–Inverse Document Frequency. It is used to convert text into numerical features by giving more importance to informative words."
    },
]


stop_words = set(stopwords.words("english"))


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    return " ".join(tokens)


# ------------- PREPARE FAQ CORPUS -------------
faq_questions = [faq["question"] for faq in FAQS]
faq_answers = [faq["answer"] for faq in FAQS]

preprocessed_questions = [preprocess_text(q) for q in faq_questions]

vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(preprocessed_questions)


def get_best_answer(user_input: str, threshold: float = 0.2) -> str:
    processed = preprocess_text(user_input)
    if not processed.strip():
        return "Please enter a valid question."

    user_vec = vectorizer.transform([processed])
    similarities = cosine_similarity(user_vec, faq_vectors)[0]

    best_idx = np.argmax(similarities)
    best_score = similarities[best_idx]

    if best_score < threshold:
        return "I'm not sure I understand your question. Please rephrase or ask something related to the project FAQs."

    return faq_answers[best_idx]


# ------------- SIMPLE CHAT UI (CONSOLE) -------------
def chat():
    print("-----------------------------------------------------")
    print("      FAQ Chatbot - AI & NLP Project (Task 2)")
    print("-----------------------------------------------------")
    print(f"Developer : {DEVELOPER_NAME}")
    print(f"Student ID: {STUDENT_ID}")
    print(f"Internship: {INTERNSHIP} ({SPONSOR})")
    print("-----------------------------------------------------")
    print("Ask me something about this project or type 'exit' to quit.")
    print()

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Bot: Thank you! Goodbye 👋")
            break

        answer = get_best_answer(user_input)
        print("Bot:", answer)
        print()


if __name__ == "__main__":
    chat()
