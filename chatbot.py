import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import TextPreprocessor

class FAQChatbot:
    def __init__(self, data_path: str):
        """
        Initializes the FAQ Chatbot, loads the dataset, and trains the TF-IDF model.
        """
        self.data_path = data_path
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer()
        self.df = None
        self.tfidf_matrix = None
        self.load_data()
        self.train()

    def load_data(self):
        """
        Loads dataset and verifies column requirements.
        """
        try:
            self.df = pd.read_csv(self.data_path)
        except Exception as e:
            raise FileNotFoundError(f"Failed to load dataset from {self.data_path}. Error: {e}")
            
        if 'Question' not in self.df.columns or 'Answer' not in self.df.columns:
            raise ValueError("The FAQ dataset must contain 'Question' and 'Answer' columns.")

    def train(self):
        """
        Preprocesses all questions and trains the TF-IDF Vectorizer.
        """
        # Create a preprocessed representation for every question in the dataset
        self.df['Processed_Question'] = self.df['Question'].apply(self.preprocessor.preprocess)
        
        # Fit vectorizer and transform the questions into a TF-IDF matrix
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['Processed_Question'])

    def get_best_response(self, user_query: str, threshold: float = 0.4):
        """
        Preprocesses user query, matches against FAQ database using Cosine Similarity.
        Returns:
            - matched_answer (str): The response answer or fallback message.
            - confidence_score (float): The maximum similarity score computed.
            - matched_question (str): The original question from FAQ dataset that matched best.
        """
        if not user_query or not user_query.strip():
            return "Please enter a valid question.", 0.0, ""

        # Preprocess query using the exact same pipeline
        processed_query = self.preprocessor.preprocess(user_query)

        # If preprocessing strips everything (e.g., query has only stop-words or punctuation)
        if not processed_query.strip():
            return (
                "Sorry, I couldn't find a relevant answer. Please try rephrasing your question.",
                0.0,
                "No strong matches found."
            )

        try:
            # Transform user query using the pre-fitted vectorizer
            query_vector = self.vectorizer.transform([processed_query])
            
            # Calculate cosine similarity with all FAQ question vectors
            similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
            
            # Identify index of the highest similarity score
            best_idx = np.argmax(similarities)
            best_score = similarities[best_idx]
            
            # Get original matching question and answer
            matched_question = self.df.iloc[best_idx]['Question']
            matched_answer = self.df.iloc[best_idx]['Answer']
            
            # Verify if similarity meets the threshold
            if best_score >= threshold:
                return matched_answer, float(best_score), matched_question
            else:
                return (
                    "Sorry, I couldn't find a relevant answer. Please try rephrasing your question.",
                    float(best_score),
                    matched_question
                )
        except Exception as e:
            # Fallback error response
            return (
                f"An error occurred while parsing your request: {str(e)}. Please try again.",
                0.0,
                "Error during calculation."
            )
