from pathlib import Path
from collections import Counter
import numpy as np

def read_documents(doc_file):
    docs = []
    labels = []
    with open(doc_file, encoding='utf-8') as f:
        for line in f:
            words = line.strip().split()
            docs.append(words[3:])
            labels.append(words[1])
    return docs, labels

# Split the reviews into training data (80%) and testing data (20%)
DATA_FILE = Path(__file__).parent.parent / "data" / "all_sentiment_shuffled.txt"
# Splits the lines into the review and its label
all_docs, all_labels = read_documents(DATA_FILE)
split_point = int(0.80*len(all_docs))
train_docs = all_docs[:split_point]
train_labels = all_labels[:split_point]
eval_docs = all_docs[split_point:]
eval_labels = all_labels[split_point:]

# Using 80% of the dataset
def train_nb(documents, labels):
    # Counter holds the number of times each word appears (from all corresponsing reviews) per class
    # Holds two different classes denoted by "pos" and "neg"
    # Counter() will count each word
    word_count = {"pos": Counter(), "neg": Counter()}

    # Counts the total number of reviews per class
    doc_count = {"pos": 0, "neg": 0}

    for doc, label in zip(documents, labels):
        # Add the words of the review to the counter for its corresponding class
        word_count[label].update(doc)
        # Add the review to the counter for this label
        doc_count[label] += 1

    # Creates a list of unique words found in both classes
    unique_words = set(word_count["pos"]) | set(word_count["neg"])

    return word_count, doc_count, unique_words

# Using 20% of the dataset
def score_doc_label(document, label, word_count, doc_count, unique_words):
    total_doc_count = doc_count["pos"] + doc_count["neg"]
    total_word_count = sum(word_count[label].values())
    total_unique_words = len(unique_words)

    score = np.log(doc_count[label] / total_doc_count)

    for word in document:
        # Check if any of the words in the review exist in the class
        # If it isn't skip the word
        if word not in unique_words:
            continue

        # Check how common the word is and add it to the score
        rarity = (word_count[label][word] + 1) / (total_word_count + total_unique_words)
        score += np.log(rarity)
    
    return score

def classify_nb(document, word_count, doc_count, unique_words):
    # Checks how well the review matches each class
    pos_score = score_doc_label(document, "pos", word_count, doc_count, unique_words)
    neg_score = score_doc_label(document, "neg", word_count, doc_count, unique_words)

    # Compare the scores
    if pos_score > neg_score:
        return "pos"

    else:
        return "neg"

def classify_documents(docs, word_count, doc_count, unique_words):
    # Create an empty list for predictions
    predictions = []
    # Loop through each review 
    for doc in docs:
        # Predict using naive bayesian classifier
        prediction = classify_nb(doc, word_count, doc_count, unique_words)
        predictions.append(prediction)
    
    return predictions

def accuracy(true_labels, guessed_labels):
    # Initialize counter to 0
    correct = 0
    for true, prediction in zip(true_labels, guessed_labels):
        if true == prediction:
            correct += 1

    return correct / len(true_labels)

# Running the classifier on training and test data
word_count, doc_count, unique_words = train_nb(train_docs, train_labels)
predictions = classify_documents(eval_docs, word_count, doc_count, unique_words)
print("Accuracy:", f"{accuracy(eval_labels, predictions)*100:.2f}%")

# Sanity check 1: "great" should score higher for pos, "bad" higher for neg
for word in ["great", "bad"]:
    p_pos = np.exp(score_doc_label([word], "pos", word_count, doc_count, unique_words))
    p_neg = np.exp(score_doc_label([word], "neg", word_count, doc_count, unique_words))
    print(word, "| pos:", p_pos, "| neg:", p_neg)

# Sanity check 2: should not crash
print("top-quality:", score_doc_label(['a', 'top-quality', 'performance'], "pos", word_count, doc_count, unique_words))

# Classify a few very small documents
for doc in [["great"], ["bad"], ["waste", "of", "money"], ["highly", "recommend"]]:
    print(doc, classify_nb(doc, word_count, doc_count, unique_words))
print()

# Looking at mistakes
mistakes = []
for doc, true, guess in zip(eval_docs, eval_labels, predictions):
    # len() for shorter reviews
    if true != guess and len(doc) < 50:
        pos = score_doc_label(doc, "pos", word_count, doc_count, unique_words)
        neg = score_doc_label(doc, "neg", word_count, doc_count, unique_words)
        prediction_gap = abs(pos - neg)
        mistakes.append((prediction_gap, true, guess, " ".join(doc)))

# Orderd them in largest prediction_gap to smallest
mistakes.sort(reverse=True)

# Analyzes which words were in which bucket
def explain(doc, word_count, unique_words):
    pos_total = sum(word_count["pos"].values())
    neg_total = sum(word_count["neg"].values())
    v = len(unique_words)

    for word in doc:
        if word not in unique_words:
            print(f"{word:15} never seen, skipped")
            continue
        p_pos = (word_count["pos"][word] + 1) / (pos_total + v)
        p_neg = (word_count["neg"][word] + 1) / (neg_total + v)
        push = np.log(p_pos) - np.log(p_neg)     # positive number = pushed toward pos
        print(f"{word:15} pos: {word_count['pos'][word]:5}  neg: {word_count['neg'][word]:5}  push: {push:+.2f}")

# Looks at 5 mistakes
for prediction_gap, true, guess, text in mistakes[:5]:
    print("real:", true, "| guessed:", guess, "| gap:", round(prediction_gap, 1))
    print(text)
    explain(text.split(), word_count, unique_words)
    print()