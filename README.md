🛡️ Fake Account Detection using Machine Learning

A Machine Learning-based web application that detects whether a social media account is **Fake** or **Authentic** using profile and behavioral features. The system is built using a **Random Forest Classifier** and provides an interactive dashboard developed with **Streamlit**.

📌 Project Overview

Fake social media accounts are widely used for spam, phishing, scams, and misinformation. This project aims to identify fake accounts by analyzing multiple profile characteristics and predicting whether an account is **Real** or **Fake** using Machine Learning.

✨ Features

- 🔍 Detect Fake & Authentic Accounts
- 🤖 Random Forest Machine Learning Model
- 📊 Interactive Streamlit Dashboard
- 📈 Real-Time Prediction
- 🎨 Modern Cybersecurity-Themed UI
- 📚 Feature Guide for Input Parameters
- ⚡ Fast and User-Friendly Interface

🛠️ Tech Stack

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Plotly

📂 Project Structure

```
FakeAccountDetection/
│
├── app.py
├── model.pkl
├── requirements.txt
├── user_fake_authentic_2class.csv
└── README.md
```

📊 Dataset Information

- **Dataset Size:** 65,326 Instagram-style account records
- **Total Features:** 17
- **Classes:**
  - ✅ Authentic Account (`r`)
  - 🚨 Fake Account (`f`)

 🤖 Machine Learning Model

- **Algorithm:** Random Forest Classifier
- **Training/Test Split:** 80:20
- **Accuracy:** Approximately **90%**

🚀 Installation

Clone the repository:

```bash
git clone https://github.com/alekhyakotaru/FakeAccountDetection.git
cd FakeAccountDetection
```

Install dependencies:

```bash
pip install streamlit pandas numpy scikit-learn plotly
```

Run the application:

```bash
streamlit run app.py
```

🎯 Input Features

The model uses the following features:

- Number of Posts
- Followers Count
- Following Count
- Bio Length
- Profile Picture
- External Link
- Caption Length
- Caption Zero Count
- Numbers in Username
- Engagement Rate (Likes)
- Engagement Rate (Comments)
- Location Tag Usage
- Hashtag Count
- Post Regularity
- Follower-to-Following Ratio
- Content Similarity Score
- Profile Information Score

📷 Sample Output

- ✅ Authentic Account
- 🚨 Fake Account Detected

🔮 Future Enhancements

- Instagram API Integration
- Automatic Feature Extraction
- Deep Learning Models
- Cloud Deployment
- Multi-Platform Fake Account Detection
