from flask import Flask, jsonify, request
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from flask_cors import CORS


app = Flask(__name__)
CORS(app)

model = pickle.load(open('spam_model.pkl','rb'))
vectorizer = pickle.load(open('vectorizer.pkl','rb'))

ps = PorterStemmer()

def preprocess_text(message):
    if not isinstance(message, str):
        message = str(message)
    
    message = re.sub('[^a-zA-Z]',' ',message)
    message = message.lower()
    words = message.split()
    
    words = [ps.stem(word) for word in words if word not in stopwords.words('english')]
    
    return ' '.join(words)


@app.route('/predict', methods = ['POST'])
def predict():
    data = request.json
    email_text = data.get('text','')
    
    cleaned = preprocess_text(email_text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]
    
    
    return jsonify({'Prediction': 'spam' if prediction == 1 else 'ham' })


if __name__ == '__main__':
    app.run(debug=True)