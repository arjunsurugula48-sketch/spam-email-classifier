import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv('data/emails.csv')

# Preprocessing
X = data['text']
y = data['label']

# Feature extraction
vectorizer = TfidfVectorizer(stop_words='english')
X_vectorized = vectorizer.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

# Model training
model = MultinomialNB(alpha=0.5)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Predictions:", y_pred)
print("Actual labels:", list(y_test))
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Save classification report to a text file
report = classification_report(y_test, y_pred)
with open("report.txt", "w") as f:
    f.write(report)
report = classification_report(y_test, y_pred)
with open("report_naive_bayes.txt", "w") as f:
    f.write(report)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Save report
report = classification_report(y_test, y_pred)
with open("report_logistic_regression.txt", "w") as f:
    f.write(report)