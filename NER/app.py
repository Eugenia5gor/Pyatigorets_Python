from flask import Flask,render_template,url_for,request
import re
import pandas as pd
import spacy
from spacy import displacy
import  ru_core_news_sm#en_core_web_sm#ru_core_web_sm
nlp = spacy.load('ru_core_news_sm') #en_core_web_sm

app = Flask(__name__)

@app.route('/')
def index():
	return render_template("index.html")


@app.route('/process', methods=["POST"])
def process():
    choice = request.form['taskoption']
    rawtext = request.form['rawtext']

    doc = nlp(rawtext)

    # Сохраняем найденные сущности
    d = []
    for ent in doc.ents:
        d.append((ent.label_, ent.text))

    # Создаем таблицу после обработки текста
    df = pd.DataFrame(d, columns=('named entity', 'output'))

    if choice == 'organization':
        results = df.loc[df['named entity'] == 'ORG', 'output']

    elif choice == 'person':
        results = df.loc[df['named entity'] == 'PER', 'output']

    elif choice == 'geopolitical':
        results = df.loc[df['named entity'] == 'LOC', 'output']

    elif choice == 'money':
        results = df.loc[df['named entity'] == 'MONEY', 'output']

    else:
        results = []

    results = results.tolist()
    num_of_results = len(results)

    return render_template(
        "index.html",
        results=results,
        num_of_results=num_of_results
    )

if __name__ == '__main__':
    app.run(debug=True)
