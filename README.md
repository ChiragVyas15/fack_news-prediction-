# fack_news-prediction-
Project Flowchart
The project is divided into two main stages: Model Training, where the fake news detector is built, and Prediction, where the model is used in a live web application.

1. Model Training (facknews.ipynb)
This is the data science phase where the model learns to distinguish between real and fake news.

Flow:
Start 🎬
Load Dataset: The process begins by loading the train.csv file, which contains a collection of news articles. Each article is labeled as either real or fake.
Data Cleaning & Preprocessing: The raw text data is prepared for the model. This is a critical step that includes:
Handling any missing values in the dataset.
Combining the author and title fields into a single content field for analysis.
Stemming: Reducing words to their root form (e.g., "running" becomes "run").
Stopword Removal: Removing common, non-informative words like "the," "a," and "is."
Text Vectorization: The cleaned text is converted into a numerical format using a TF-IDF Vectorizer. This technique measures how important a word is to a document in the collection, allowing the machine learning model to process the text.
Split Data: The dataset is divided into a training set (to build the model) and a testing set (to evaluate it).
Train the Model: A Logistic Regression model is trained on the vectorized training data. It learns the patterns that differentiate fake news from real news.
Evaluate Performance: The model's accuracy is tested on the unseen test data, and a confusion matrix is created to see how well it performed.
End of Training 🏆

2. Prediction (app.py)
This is the deployment stage where the trained model is used in a web application to classify new, user-provided news content.
Flow:

Start 🚀
User Enters News Content: A user visits the Streamlit web app and enters the author and title of a news article into a text box.
Train on First Run: The app.py script is set up to automatically train the model on the train.csv data the first time it's run and caches the result. This means the model is ready to go for all subsequent users.
Preprocess User Input: The text entered by the user goes through the exact same stemming and cleaning process that was used on the training data. This ensures consistency.
Vectorize User Input: The cleaned user text is transformed into a numerical vector using the same TF-IDF Vectorizer from the training phase.
Make a Prediction: The vectorized input is fed to the trained Logistic Regression model, which predicts whether the news is "Real" or "Fake."
Display the Result: The prediction is displayed to the user on the web page, instantly telling them the likely classification of their news article.

End of Prediction 🎉
