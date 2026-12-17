# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 11:27:39 2026

@author: zheny
"""

# %% Импорты
import re
from collections import Counter

import numpy as np
import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk import regexp_tokenize
from nltk.corpus import stopwords
from pymorphy3 import MorphAnalyzer   # pymorphy2 на новых Python не работает

nltk.download("stopwords")            # скачать список стоп-слов (нужен интернет)

# %% Чтение датасета
# Укажите имя вашего скачанного файла (положите его рядом со скриптом
# или впишите полный путь, например r"D:\Python\Pyatigorets_Python\Prep\train.csv")
FILE = "sensitive_topics.csv"

# sep=None сам определит разделитель (запятая, табуляция и т. д.)
df = pd.read_csv(FILE, encoding="utf-8", sep=None, engine="python")
print(df.shape)
print(df.columns.tolist())
print(df.head())

# В датасете столбец с текстом называется "text", остальные столбцы - метки тем
TEXT_COL = "text"
LABEL_COLS = [c for c in df.columns if c != TEXT_COL]

# Убираем пустые строки, чтобы не падали str-функции
df = df.dropna(subset=[TEXT_COL]).reset_index(drop=True)

# %% Метки: сколько текстов относится к каждой теме
# В метках бывают дробные значения (0.8, 0.22 и т. д.) - это доля согласия
# разметчиков. Считаем тему "присутствующей", если значение >= 0.5
topic_counts = (df[LABEL_COLS] >= 0.5).sum().sort_values(ascending=False)
print(topic_counts)

# Одна бинарная колонка на тему и общая строка с темами текста
df[LABEL_COLS] = (df[LABEL_COLS] >= 0.5).astype(int)
df["topics"] = df[LABEL_COLS].apply(
    lambda r: ", ".join([c for c in LABEL_COLS if r[c] == 1]) or "none", axis=1
)
print(df[["topics"]].head())

# %% Служебные токены датасета
# В текстах встречается заглушка NUMBER (вместо чисел) - это не слово, удаляем её
df["text_clean"] = df[TEXT_COL].str.replace(r"\bNUMBER\w*", " ", regex=True)

# %% Нижний регистр. Например, Товар --> товар, УРА --> ура
df["text_lower"] = df["text_clean"].str.lower()
print(df["text_lower"].head())

# %% Удаление пунктуации
# В новых версиях pandas для регулярных выражений нужно явно писать regex=True
df["text_punct"] = df["text_lower"].str.replace(r"[^\w\s]", " ", regex=True)
print(df["text_punct"].head())

# %% Удаление стоп-слов (из nltk)
STOPWORDS = set(stopwords.words("russian"))

# Назвали функцию remove_stopwords, а не stopwords, чтобы не затереть
# импортированный объект stopwords из nltk (так было в лекции)
def remove_stopwords(text):
    return " ".join([w for w in str(text).split() if w not in STOPWORDS])

df["text_stop"] = df["text_punct"].apply(remove_stopwords)
print(df["text_stop"].head())

# %% Удаление высокочастотных слов
cnt = Counter()
for text in df["text_stop"].values:
    for word in text.split():
        cnt[word] += 1
print(cnt.most_common(10))

freq_words = set(w for (w, wc) in cnt.most_common(10))

def remove_freqwords(text):
    return " ".join([w for w in str(text).split() if w not in freq_words])

df["text_common"] = df["text_stop"].apply(remove_freqwords)
print(df["text_common"].head())

# %% Удаление низкочастотных слов
rare_words = set(
    pd.Series(" ".join(df["text_common"]).split()).value_counts()[-10:].index
)
df["text_rare"] = df["text_common"].apply(
    lambda x: " ".join(w for w in x.split() if w not in rare_words)
)
print(df["text_rare"].head())

# %% Удаление эмодзи
def remove_emoji(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(r"", text)

df["text_rare"] = df["text_rare"].apply(remove_emoji)

# %% Удаление цифр
df["text_nonum"] = df["text_rare"].str.replace(r"\d+", "", regex=True)
print(df["text_nonum"].head())

# %% Удаление URL
def remove_urls(text):
    url_pattern = re.compile(r"https?://\S+|www\.\S+")
    return url_pattern.sub("", text)

df["text_rare"] = df["text_rare"].apply(remove_urls)

# %% Удаление HTML-тегов
def remove_html(text):
    # html.parser встроен в Python, отдельный lxml не нужен
    return BeautifulSoup(text, "html.parser").get_text()

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="bs4")
df["text_rare"] = df["text_rare"].apply(remove_html)

# %% Токенизация
def tokenization(text):
    return [t for t in re.split(r"\W+", text) if t]   # убираем пустые токены

df["text_token"] = df["text_rare"].apply(lambda x: tokenization(x.lower()))
print(df[["text_token"]].head())

# %% Токенизация + лемматизация (pymorphy3 + nltk)
morph = MorphAnalyzer()

def tokenize_lemmas(sent, pat=r"(?u)\b\w\w+\b"):
    return [morph.parse(tok)[0].normal_form for tok in regexp_tokenize(sent, pat)]

df["text_lemm"] = df["text_rare"].map(lambda x: " ".join(tokenize_lemmas(x)))
print(df[["text_lemm"]].head())

# %% Итоговая цепочка для классификации (машинное обучение)
# нижний регистр, без NUMBER, цифр, пунктуации, стоп-слов, эмодзи, ссылок,
# html + лемматизация
df["text_ready"] = df['text'].str.replace(r"\bNUMBER\w*", " ", regex=True).str.lower()
df["text_ready"] = df["text_ready"].str.replace(r"\d+", "", regex=True)
df["text_ready"] = df["text_ready"].apply(remove_urls)      # ссылки до пунктуации
df["text_ready"] = df["text_ready"].str.replace(r"[^\w\s]", " ", regex=True)
df["text_ready"] = df["text_ready"].apply(remove_stopwords)
df["text_ready"] = df["text_ready"].apply(remove_emoji)
df["text_ready"] = df["text_ready"].apply(remove_html)
df["text_ready"] = df["text_ready"].map(lambda x: " ".join(tokenize_lemmas(x)))
print(df[["text", "text_ready", "topics"]].head())

# %% Сохранение результата
df.to_csv("sensitive_topics_preprocessed.csv", index=False, encoding="utf-8")
print("Готово: sensitive_topics_preprocessed.csv")