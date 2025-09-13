

# 📧 Spam Email Detection using Scikit-learn

This project implements a **Machine Learning model** to classify SMS messages as **Spam** or **Ham (Not Spam)** using **Scikit-learn’s Naive Bayes classifier**.
It also includes **data visualization** with Confusion Matrix Heatmaps and **Word Clouds** for spam/ham messages.

---

## 🛠 Features

* Load and preprocess SMS spam dataset.
* Encode labels (`spam=1`, `ham=0`).
* Train-Test Split for evaluation.
* Build ML pipeline with:

  * `CountVectorizer` (Tokenization)
  * `TfidfTransformer` (TF-IDF weighting)
  * `MultinomialNB` (Naive Bayes Classifier)
* Model evaluation with:

  * Confusion Matrix
  * Classification Report
  * Accuracy Score
* Visualizations:

  * Heatmap for Confusion Matrix
  * Word Clouds for Spam and Ham messages
* Test the model with **custom messages**.

---

## 📂 Dataset

Dataset is taken from [Markham’s PyCon Tutorial Dataset](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv).

* **Rows**: \~5574
* **Columns**:

  * `label`: Spam/Ham
  * `message`: SMS text

---

## 📊 Example Output

**Confusion Matrix Heatmap**:
Shows the number of correct vs incorrect predictions.

**Word Clouds**:

* Spam messages highlight common words like *win, offer, claim, free*.
* Ham messages highlight regular conversational words.

---

## 📦 Installation & Setup

1. Clone the repository:

   
   git clone https://github.com/<your-username>/spam-email-detection.git
   cd spam-email-detection
  

2. Install dependencies:

   
   pip install -r requirements.txt
   

3. Run the project:

   
   python spam_detector.py
  

---



## 🚀 Usage

Run the script and:

* The model will train and test automatically.
* It will display confusion matrix heatmaps and word clouds.
* You can test custom SMS messages at the end.

Example:

```
Message: Congratulations! You won a lottery worth $1000. Claim now.  
 -> Prediction: Spam  

Message: Hi, are we meeting tomorrow at 10am?  
 -> Prediction: Ham  
```

---

## 📌 Future Enhancements

* Use deep learning models (e.g., LSTM, BERT) for better accuracy.
* Deploy as a **Flask/Django web app**.
* Build a **real-time spam filter API**.

---

## 👩‍💻 Author

**Kavya C. L.**
📧 [Email](mailto:kavyacl@myyahoo.com) | 🌐 GitHub: [KavyaCL](https://github.com/KavyaCL)

---


