from flask import Flask, render_template, request
import pandas as pd
import pickle
import re
import nltk
from nltk.corpus import stopwords
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from wordcloud import WordCloud
import numpy as np

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

app = Flask(__name__)

model = pickle.load(open('model/sentiment_model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join([w for w in text.split() if w not in stop_words])
    return text

def generate_charts(df):
    counts = df['sentiment'].value_counts().to_dict()

    colors = {
        'Positive': '#68d391',
        'Negative': '#fc8181',
        'Neutral':  '#f6e05e'
    }
    chart_colors = [colors.get(k, '#a0aec0') for k in counts.keys()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor('#16213e')

    # Pie chart
    axes[0].pie(counts.values(), labels=counts.keys(),
                autopct='%1.1f%%', colors=chart_colors,
                textprops={'color': 'white', 'fontsize': 13},
                wedgeprops={'edgecolor': '#16213e', 'linewidth': 2})
    axes[0].set_title('Sentiment Distribution', color='#ffd200',
                      fontsize=15, fontweight='bold')
    axes[0].set_facecolor('#16213e')

    # Bar chart
    bars = axes[1].bar(counts.keys(), counts.values(), color=chart_colors,
                       edgecolor='#16213e', linewidth=1.5, width=0.5)
    axes[1].set_title('Review Count by Sentiment', color='#ffd200',
                      fontsize=15, fontweight='bold')
    axes[1].set_facecolor('#1a1a2e')
    axes[1].tick_params(colors='white')
    axes[1].yaxis.label.set_color('white')
    for spine in axes[1].spines.values():
        spine.set_edgecolor('#444')
    for bar, val in zip(bars, counts.values()):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                     str(val), ha='center', color='white', fontweight='bold')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor='#16213e')
    buf.seek(0)
    chart = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()

    # Word Cloud
    all_text = ' '.join(df['clean'].dropna().tolist())
    wc = WordCloud(width=900, height=350, background_color='#1a1a2e',
                   colormap='autumn', max_words=100,
                   contour_color='#f7971e', contour_width=1).generate(all_text)
    wc_buf = io.BytesIO()
    plt.figure(figsize=(10, 4), facecolor='#1a1a2e')
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(wc_buf, format='png', facecolor='#1a1a2e')
    wc_buf.seek(0)
    wordcloud = base64.b64encode(wc_buf.read()).decode('utf-8')
    plt.close()

    return chart, wordcloud, counts

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    chart = None
    wordcloud = None
    counts = {}
    total = 0

    if request.method == 'POST':
        file = request.files['file']
        df = pd.read_csv(file)
        df['clean'] = df['reviews_list'].apply(clean_text)
        X = vectorizer.transform(df['clean'])
        df['sentiment'] = model.predict(X)
        chart, wordcloud, counts = generate_charts(df)
        total = len(df)
        results = df[['reviews_list', 'sentiment']].head(100).to_dict(orient='records')

    return render_template('index.html',
                           results=results, chart=chart,
                           wordcloud=wordcloud, counts=counts,
                           total=total)

if __name__ == '__main__':
    app.run(debug=True)