import string
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def download_nltk_resources():
    """
    Safely download NLTK resources only if they are not already installed.
    """
    resources = {
        'tokenizers/punkt': 'punkt',
        'corpora/stopwords': 'stopwords',
        'corpora/wordnet': 'wordnet',
        'corpora/omw-1.4': 'omw-1.4'
    }
    for search_path, download_name in resources.items():
        try:
            nltk.data.find(search_path)
        except LookupError:
            nltk.download(download_name, quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.use_nltk = True
        try:
            download_nltk_resources()
            self.lemmatizer = WordNetLemmatizer()
            self.stop_words = set(stopwords.words('english'))
        except Exception as e:
            # Fallback initialization in case of offline environment or download error
            self.use_nltk = False
            self.stop_words = {
                "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
                "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
                "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
                "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", 
                "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
                "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", 
                "for", "with", "about", "against", "between", "into", "through", "during", "before", 
                "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", 
                "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", 
                "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", 
                "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", 
                "will", "just", "don", "should", "now"
            }
            print(f"NLTK setup failed ({e}). Reverting to regex-based preprocessing fallback.")

    def preprocess(self, text: str) -> str:
        """
        Cleans and tokenizes raw text:
        1. Converts to lowercase.
        2. Splits into tokens (words).
        3. Removes punctuation and special characters.
        4. Filters out stop-words.
        5. Performs lemmatization.
        """
        if not text or not isinstance(text, str):
            return ""
        
        # 1. Lowercasing
        text = text.lower()
        
        if self.use_nltk:
            try:
                # 2. Tokenization using NLTK
                tokens = word_tokenize(text)
                cleaned_tokens = []
                for word in tokens:
                    # 3. Punctuation removal
                    word_clean = "".join([char for char in word if char not in string.punctuation])
                    if word_clean:
                        # 4. Stop-word removal
                        if word_clean not in self.stop_words:
                            # 5. Lemmatization
                            lemma = self.lemmatizer.lemmatize(word_clean)
                            cleaned_tokens.append(lemma)
                return " ".join(cleaned_tokens)
            except Exception:
                # Fall through to fallback preprocessor if nltk functions crash
                pass
                
        # Regex-based Fallback Preprocessor
        tokens = re.findall(r'\b\w+\b', text)
        cleaned_tokens = []
        for word in tokens:
            if word not in self.stop_words:
                # Simple plural-stripping as an elementary lemmatization fallback
                if word.endswith('s') and len(word) > 3 and not word.endswith('ss'):
                    word = word[:-1]
                cleaned_tokens.append(word)
        return " ".join(cleaned_tokens)
