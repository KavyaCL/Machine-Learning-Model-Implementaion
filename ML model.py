!pip install wordcloud


# ==============================================
# MACHINE LEARNING MODEL IMPLEMENTATION
# Example: Spam Email Detection using Scikit-learn
# ==============================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline

# 2. Load dataset
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep="\t", header=None, names=['label', 'message'])

print("Dataset shape:", df.shape)
print(df.head())

# 3. Encode labels (spam=1, ham=0)
df['label_num'] = df.label.map({'ham':0, 'spam':1})

# Features (X) and target (y)
X = df['message']
y = df['label_num']

# 4. Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build Pipeline (Vectorization + Model)
text_clf = Pipeline([
    ('vect', CountVectorizer()),        
    ('tfidf', TfidfTransformer()),      
    ('clf', MultinomialNB()),           
])

# 6. Train model
text_clf.fit(X_train, y_train)

# 7. Predict on test data
y_pred = text_clf.predict(X_test)

# 8. Evaluate model
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nAccuracy:", accuracy_score(y_test, y_pred))

# 9. Visualize Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
            xticklabels=['Ham','Spam'], yticklabels=['Ham','Spam'])
plt.title("Confusion Matrix - Spam Detection")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# 10. Word Cloud Visualization
spam_words = " ".join(df[df.label=="spam"]['message'])
ham_words = " ".join(df[df.label=="ham"]['message'])

plt.figure(figsize=(12,6))

# Spam WordCloud
plt.subplot(1,2,1)
wc_spam = WordCloud(width=500, height=400, background_color="black", colormap="Reds").generate(spam_words)
plt.imshow(wc_spam, interpolation="bilinear")
plt.axis("off")
plt.title("Spam Messages WordCloud", fontsize=14)

# Ham WordCloud
plt.subplot(1,2,2)
wc_ham = WordCloud(width=500, height=400, background_color="white", colormap="Blues").generate(ham_words)
plt.imshow(wc_ham, interpolation="bilinear")
plt.axis("off")
plt.title("Ham Messages WordCloud", fontsize=14)

plt.show()

# 11. Try with custom messages
sample_messages = ["Congratulations! You won a lottery worth $1000. Claim now.",
                   "Hi, are we meeting tomorrow at 10am?",
                   "Limited time offer!!! Click here to win big."]

predictions = text_clf.predict(sample_messages)
for msg, label in zip(sample_messages, predictions):
    print(f"Message: {msg}\n -> Prediction: {'Spam' if label==1 else 'Ham'}\n")
