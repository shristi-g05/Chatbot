# FAQ Chatbot using NLP and Cosine Similarity

This is a complete, modular, production-ready Frequently Asked Questions (FAQ) Chatbot. It leverages Natural Language Processing (NLP) techniques to preprocess user queries and matches them with a predefined FAQ dataset using TF-IDF representation and Cosine Similarity scoring. 

The front-end is built using Streamlit, offering a modern, sleek chat interface with visual indicators for match confidence, a sample query panel, and custom user controls.

## Key Features

1. **Predefined FAQ Dataset**: Contains over 30 questions and answers covering e-commerce (ApexCart) topics such as shipments, refunds, payment security, coupons, and customer support.
2. **Robust NLP Pipeline**:
   - Case normalization
   - Text tokenization
   - Punctuation and special character removal
   - Stop-word removal
   - Word lemmatization using WordNet
   - Automatic fallback to regex-based preprocessing if offline NLTK downloads fail
3. **Similarity Engine**:
   - Converts clean tokens into numerical vectors using `TfidfVectorizer`.
   - Computes query proximity against the FAQ matrix using `cosine_similarity`.
   - Compares the top similarity against a user-controlled slider threshold.
4. **Modern UI Layout**:
   - Clean, dark-themed gradient header card.
   - Live confidence score display for match verification.
   - Interactive sidebar containing:
     - Similarity threshold controls ($0.1$ to $0.9$).
     - Preset clickable sample questions.
     - Live statistics panel (DB size, Active NLP engine).
     - Reset Chat button.
5. **Chat Session Preservation**: Chat history is retained throughout the session using Streamlit state management.

---

## Project Structure

```text
faq_chatbot/
├── app.py             # Streamlit app layout, styling, and session management
├── chatbot.py         # Data parser, TF-IDF builder, similarity scoring calculations
├── preprocessing.py   # NLTK resources setup and clean-up pipeline (with fallback)
├── faq_data.csv       # Predefined 30+ FAQ question and answer entries
├── requirements.txt   # Target python library dependencies
└── README.md          # Setup guides, installation details, and usage documentation
```

---

## Installation & Setup Instructions

Ensure you have **Python 3.8 or higher** installed. Follow these steps to run the application locally:

### 1. Create a Virtual Environment (Optional but Recommended)
Open your terminal (PowerShell, Command Prompt, or Bash) in the project directory and run:
```bash
python -m venv venv
```

### 2. Activate the Virtual Environment
- **Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate.bat
  ```
- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies
Install all required libraries using `pip`:
```bash
pip install -r requirements.txt
```
*Note: During the first startup, NLTK will automatically download necessary resources (`punkt`, `stopwords`, `wordnet`, `omw-1.4`). Ensure you are connected to the internet during first run. If offline, the chatbot will automatically transition to its regex fallback engine.*

### 4. Run the Chatbot
Launch the Streamlit app:
```bash
streamlit run app.py
```

Streamlit will compile and spin up the local webserver. It will print the local URL (usually `http://localhost:8501`) to open in your browser.

---

## Preprocessing Pipeline Details

Every question in the dataset and each user query is processed through the following pipeline:

```mermaid
graph TD
    A[Raw Input Text] --> B[Lowercase Conversion]
    B --> C[Tokenization word splits]
    C --> D[Punctuation & Special Char Stripping]
    D --> E[Stop-word Filtering e.g., the, at, is]
    E --> F[Lemmatization e.g., orders -> order]
    F --> G[Clean Tokens Output]
```

## Cosine Similarity Mechanism

The match score is determined by:
$$\text{Similarity}(\mathbf{A}, \mathbf{B}) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$

Where:
- $\mathbf{A}$ represents the TF-IDF vector of the user query.
- $\mathbf{B}$ represents the TF-IDF vector of an FAQ question.

If the similarity score is greater than or equal to the configured threshold (default $0.4$), the matched answer is shown alongside a purple confidence indicator showing the percentage match. If the similarity score is lower than the threshold, a polite fallback message is returned, showing the closest attempt in red below it for debugging transparency.
