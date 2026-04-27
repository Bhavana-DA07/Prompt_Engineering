"""
Smart Email Spam Classification System
=========================================
A comprehensive pipeline for classifying emails as spam or not spam.
Features:
- Text cleaning pipeline (HTML removal, special chars, regex)
- Stop word removal
- Stemming vs Lemmatization comparison
- Bag of Words (BoW) feature extraction
- Classification using Naive Bayes
"""

import re
import html
from collections import Counter

# ============================================================================
# SAMPLE EMAIL DATA
# ============================================================================

SPAM_EMAILS = [
    """<html><body><p>Congratulations! You've won a FREE iPhone 15! 
    Click here to claim your prize now! Limited time offer!!!</p></body></html>""",
    
    """<html><body><p>Dear Winner, You have been selected for a $1,000,000 
    cash prize. Send your bank details to claim money immediately.</p></body></html>""",
    
    """<html><body><p>BUY NOW! Cheap medications without prescription. 
    Best prices guaranteed! 50% off on all products.</p></body></html>""",
    
    """<html><body><p>Your account has been compromised! Verify your 
    identity now to avoid suspension. Click the link below.</p></body></html>""",
    
    """<html><body><p>Make money from home! Easy work, big profits! 
    Start today! www.get-rich-quick.com</p></body></html>"""
]

HAM_EMAILS = [
    """<html><body><p>Hi John, Just wanted to follow up on our meeting 
    scheduled for tomorrow at 3 PM. Please confirm your availability.</p></body></html>""",
    
    """<html><body><p>Dear Team, Please find attached the quarterly 
    report for your review. Let me know if you have any questions.</p></body></html>""",
    
    """<html><body><p>Hello, Thank you for your order #12345. Your 
    package will be delivered within 3-5 business days.</p></body></html>""",
    
    """<html><body><p>Hi Sarah, Can we reschedule our lunch meeting? 
    I have a conflict at noon but can make it at 1 PM instead.</p></body></html>""",
    
    """<html><body><p>Team, The project deadline has been extended to 
    next Friday. Please update your task status accordingly.</p></body></html>"""
]


# ============================================================================
# STEP 1: TEXT CLEANING PIPELINE
# ============================================================================

def remove_html_tags(text):
    """Remove HTML tags using regex."""
    clean = re.sub(r'<[^>]+>', ' ', text)
    clean = html.unescape(clean)
    return clean


def remove_special_characters(text):
    """Remove special characters using regex."""
    clean = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?]', '', text)
    return clean


def normalize_whitespace(text):
    """Normalize whitespace using regex."""
    return re.sub(r'\s+', ' ', text).strip()


def clean_text_pipeline(text):
    """Complete text cleaning pipeline."""
    text = remove_html_tags(text)
    text = text.lower()
    text = remove_special_characters(text)
    text = normalize_whitespace(text)
    return text


# ============================================================================
# STEP 2: STOP WORD REMOVAL
# ============================================================================

STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'you', 'your', 'the', 'and',
    'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'do', 'does', 'did', 'but', 'if', 'or', 'because', 'as', 'until',
    'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
    'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
    'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'can', 'will',
    'just', 'should', 'now'
}


def remove_stop_words(text):
    """Remove stop words from text."""
    words = text.split()
    return ' '.join([w for w in words if w not in STOP_WORDS])


# ============================================================================
# STEP 3: STEMMING VS LEMMATIZATION
# ============================================================================

class SimpleStemmer:
    """Simple Porter-like stemmer."""
    
    def stem(self, word):
        word = word.lower()
        suffixes = [('ational', 'ate'), ('tional', 'tion'), ('ing', ''), ('ed', '')]
        for suffix, replacement in suffixes:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[:-len(suffix)] + replacement
        return word
    
    def stem_text(self, text):
        return ' '.join([self.stem(w) for w in text.split()])


class SimpleLemmatizer:
    """Simple rule-based lemmatizer."""
    
    def __init__(self):
        self.lemma_dict = {
            'running': 'run', 'walking': 'walk', 'going': 'go', 'eating': 'eat',
            'writing': 'write', 'reading': 'read', 'playing': 'play', 'working': 'work',
            'selected': 'select', 'compromised': 'compromise', 'guaranteed': 'guarantee',
            'delivered': 'deliver', 'extended': 'extend', 'scheduled': 'schedule',
            'attached': 'attach', 'confirmed': 'confirm', 'updated': 'update', 'won': 'win'
        }
    
    def lemmatize(self, word):
        word = word.lower()
        if word in self.lemma_dict:
            return self.lemma_dict[word]
        if word.endswith('ing') and len(word) > 4:
            return word[:-3]
        if word.endswith('ed') and len(word) > 3:
            return word[:-2]
        return word
    
    def lemmatize_text(self, text):
        return ' '.join([self.lemmatize(w) for w in text.split()])


# ============================================================================
# STEP 4: BAG OF WORDS (BoW)
# ============================================================================

class BagOfWords:
    """Bag of Words feature extractor."""
    
    def __init__(self):
        self.vocabulary = {}
    
    def fit(self, documents):
        word_counts = Counter()
        for doc in documents:
            word_counts.update(doc.split())
        self.vocabulary = {word: i for i, word in enumerate(word_counts.keys())}
        return self
    
    def transform(self, documents):
        features = []
        for doc in documents:
            feature_vec = [0] * len(self.vocabulary)
            for word in doc.split():
                if word in self.vocabulary:
                    feature_vec[self.vocabulary[word]] += 1
            features.append(feature_vec)
        return features
    
    def fit_transform(self, documents):
        self.fit(documents)
        return self.transform(documents)


# ============================================================================
# STEP 5: NAIVE BAYES CLASSIFIER
# ============================================================================

class NaiveBayesClassifier:
    """Naive Bayes classifier with Laplace smoothing."""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_probs = {}
        self.word_probs = {}
        self.classes = []
    
    def fit(self, X, y):
        self.classes = list(set(y))
        n_docs = len(X)
        
        for c in self.classes:
            docs_c = sum(1 for label in y if label == c)
            self.class_probs[c] = docs_c / n_docs
            
            self.word_probs[c] = {}
            total_words = sum(sum(f) for f, label in zip(X, y) if label == c)
            n_words = len(X[0])
            
            for wi in range(n_words):
                word_count = sum(f[wi] for f, label in zip(X, y) if label == c)
                self.word_probs[c][wi] = (word_count + self.alpha) / (total_words + self.alpha * n_words)
        return self
    
    def predict(self, X):
        predictions = []
        for features in X:
            best_class, best_prob = None, -float('inf')
            for c in self.classes:
                log_prob = sum(features[wi] * self.word_probs[c].get(wi, 1e-10) for wi in range(len(features)))
                log_prob += self.class_probs.get(c, 1e-10)
                if log_prob > best_prob:
                    best_prob, best_class = log_prob, c
            predictions.append(best_class)
        return predictions


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    print("=" * 60)
    print(" SMART EMAIL SPAM CLASSIFICATION SYSTEM")
    print("=" * 60)
    
    all_emails = SPAM_EMAILS + HAM_EMAILS
    labels = ['spam'] * len(SPAM_EMAILS) + ['ham'] * len(HAM_EMAILS)
    
    print(f"\nTotal: {len(all_emails)} emails (5 spam, 5 ham)")
    
    # Step 1: Clean text
    print("\n--- STEP 1: TEXT CLEANING ---")
    cleaned_emails = [clean_text_pipeline(email) for email in all_emails]
    print(f"Cleaned {len(cleaned_emails)} emails")
    
    # Step 2: Remove stop words
    print("\n--- STEP 2: STOP WORD REMOVAL ---")
    emails_no_stopwords = [remove_stop_words(email) for email in cleaned_emails]
    print(f"Removed {len(STOP_WORDS)} stop words")
    
    # Step 3: Stemming vs Lemmatization
    print("\n--- STEP 3: STEMMING VS LEMMATIZATION ---")
    stemmer = SimpleStemmer()
    lemmatizer = SimpleLemmatizer()
    
    stemmed = stemmer.stem_text(emails_no_stopwords[0])
    lemmatized = lemmatizer.lemmatize_text(emails_no_stopwords[0])
    print(f"Stemming: {stemmed[:50]}...")
    print(f"Lemmatization: {lemmatized[:50]}...")
    
    final_emails = [lemmatizer.lemmatize_text(email) for email in emails_no_stopwords]
    
    # Step 4: Bag of Words
    print("\n--- STEP 4: BAG OF WORDS ---")
    bow = BagOfWords()
    X = bow.fit_transform(final_emails)
    print(f"Feature matrix: {len(X)} x {len(X[0])}")
    
    # Step 5: Classification
    print("\n--- STEP 5: CLASSIFICATION ---")
    classifier = NaiveBayesClassifier(alpha=1.0)
    classifier.fit(X, labels)
    predictions = classifier.predict(X)
    
    # Results
    correct = sum(1 for a, p in zip(labels, predictions) if a == p)
    accuracy = correct / len(labels) * 100
    
    print("\n" + "=" * 60)
    print(f" ACCURACY: {accuracy:.0f}% ({correct}/{len(labels)} correct)")
    print("=" * 60)


if __name__ == "__main__":
    main()