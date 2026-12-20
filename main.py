import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

# 1. Загрузка данных
path = Path('/kaggle/input/datasets/arinaefimova/avito55')
train = pd.read_csv(path / 'train.csv', dtype=str, keep_default_na=False)
val = pd.read_csv(path / 'val.csv', dtype=str, keep_default_na=False)
test = pd.read_csv(path / 'test.csv', dtype=str, keep_default_na=False)
print('Train:', train.shape, 'Val:', val.shape, 'Test:', test.shape)

# 2. Поиск чисел и денежных единиц
# Группы тысяч могут разделяться пробелом, точкой или апострофом
number_pattern = r'(?<![\w.,’\'])\d+(?:(?:[ \u00a0.,’\']\d{3})(?!\d))*(?:[.,]\d+)?'
unit_pattern = (r'\s*(?:(?:тысяч(?:а|и|у|ей)?|тыщ|тыс|т|миллион(?:а|ов)?|мил|млн|мл|кк|к)'
                r'\.?\s*(?:р(?:уб(?:лей|ля|ль)?)?\.?|₽)?|'
                r'руб(?:лей|ля|ль)?\.?|р\.?|₽|\$|€)(?![а-яёa-z])')
# Ограниченный словарь для извлечения текстовых цен.
word_pattern = (r'(?<!\w)(?:ноль|нуль|один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|'
                r'десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|'
                r'семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|'
                r'семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|'
                r'семьсот|восемьсот|девятьсот|двухсот|трехсот|трёхсот|четырехсот|пятисот|'
                r'шестисот|семисот|восьмисот|девятисот|тысяча|миллион)(?!\w)')
number_re = re.compile(number_pattern)
unit_re = re.compile(unit_pattern, re.I)
word_re = re.compile(word_pattern, re.I)
tag_re = re.compile(r'<[^>]*>')

# 3. Числовое значение для сравнения цен
word_values = dict(zip(
    'ноль нуль один одна два две три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот двухсот трехсот трёхсот четырехсот пятисот шестисот семисот восьмисот девятисот'.split(),
    [0,0,1,1,2,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,30,40,50,60,70,80,90,100,200,300,400,500,600,700,800,900,200,300,300,400,500,600,700,800,900]))


def numeric_value(candidate):
    s = candidate.lower().strip()
    match = number_re.search(s)
    if match:
        number = re.sub(r"[ \u00a0’']", '', match.group())
        if re.fullmatch(r'\d+[.,]\d{3}', number):
            number = number.replace('.', '').replace(',', '')
        else:
            number = number.replace(',', '.')
        # Несколько групп тысяч, например 5.800.000.
        if number.count('.') > 1:
            number = number.replace('.', '')
        value = float(number)
        suffix = s[match.end():].strip()
    else:
        match = word_re.search(s)
        if not match:
            return 0
        word = match.group()
        value = 1000 if word == 'тысяча' else 1000000 if word == 'миллион' else word_values.get(word, 0)
        suffix = s[match.end():].strip()
    if suffix.startswith(('млн', 'мил', 'мл', 'кк')):
        value *= 1000000
    elif suffix.startswith(('тыс', 'тыщ', 'т', 'к')):
        value *= 1000
    return value


# 4. Возможные цены
def extract_candidates(text):
    candidates = []
    for match in number_re.finditer(text):
        start, end = match.span()
        candidates.append((text[start:end], start, end))
        unit = unit_re.match(text, end)
        if unit:
            candidates.append((text[start:unit.end()], start, unit.end()))
    for match in word_re.finditer(text):
        start, end = match.span()
        candidates.append((text[start:end], start, end))
        unit = unit_re.match(text, end)
        if unit:
            candidates.append((text[start:unit.end()], start, unit.end()))
    return candidates


# 5. Контекст кандидата
def make_features(text, candidate, start, end, vertical, previous):
    left = text[max(0, start - 60):start]
    right = text[end:end + 60]
    return (f'VERTICAL {vertical} LEFT {left} PRICE {candidate} '
            f'RIGHT {right} PREVIOUS {previous[-100:]}').lower()


# 6. Подготовка кандидатов из сообщений покупателя
def prepare_candidates(df, training=False):
    rows = []
    for _, row in df.iterrows():
        target = row['target'].strip() if training else ''
        try:
            messages = json.loads(row['payload'])
        except (json.JSONDecodeError, TypeError):
            messages = []
        previous = ''
        for message in messages:
            text = tag_re.sub(' ', str(message.get('text', '')))
            if message.get('side') is False:
                for candidate, start, end in extract_candidates(text):
                    rows.append({
                        'chat_id': row['chat_id'],
                        'candidate': candidate,
                        'value': numeric_value(candidate),
                        'features': make_features(text, candidate, start, end, row['vertical'], previous),
                        'label': int(candidate == target)
                    })
            previous = text
    return pd.DataFrame(rows, columns=['chat_id', 'candidate', 'value', 'features', 'label'])


train_candidates = prepare_candidates(train, True)
val_candidates = prepare_candidates(val, True)
test_candidates = prepare_candidates(test)
print('Кандидатов:', len(train_candidates), len(val_candidates), len(test_candidates))
print('\nПримеры кандидатов:')
print(train_candidates[['candidate', 'value', 'label']].head(10).to_string(index=False))

# 7. Обучение модели
model = make_pipeline(
    TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2,
                    max_features=150000, sublinear_tf=True),
    LogisticRegression(C=2, class_weight='balanced', solver='liblinear',
                       max_iter=1000, random_state=42)
)
print('\nОбучение модели...')
model.fit(train_candidates['features'], train_candidates['label'])
print('Модель обучена!')

# Признаки
vectorizer = model.named_steps['tfidfvectorizer']
classifier = model.named_steps['logisticregression']
features = pd.DataFrame({'feature': vectorizer.get_feature_names_out(),
                         'weight': classifier.coef_[0]})
print('\nПризнаки с наибольшим положительным весом:')
print(features.sort_values('weight', ascending=False).head(20).to_string(index=False))

# 8. Вероятности и выбор максимальной цены
for candidates in (val_candidates, test_candidates):
    if not candidates.empty:
        candidates['probability'] = model.predict_proba(candidates['features'])[:, 1]


def make_predictions(df, candidates, threshold):
    predictions = dict.fromkeys(df['chat_id'], 'NONE')
    if candidates.empty:
        return df['chat_id'].map(predictions)
    selected = candidates[candidates['probability'] >= threshold]
    selected = selected.sort_values(['value', 'probability'], ascending=[False, False])
    selected = selected.drop_duplicates('chat_id')
    for _, row in selected.iterrows():
        predictions[row['chat_id']] = row['candidate']
    return df['chat_id'].map(predictions)


# 9. Проверка качества по категориям
def macro_f1(df, predictions):
    scores = []
    for vertical in df['vertical'].unique():
        mask = df['vertical'] == vertical
        scores.append(f1_score(df.loc[mask, 'target'], predictions.loc[mask],
                               average='macro', zero_division=0))
    return np.mean(scores)


best_score = -1
best_threshold = 0.5
print('\nПодбор порога:')
for threshold in np.arange(0.20, 0.91, 0.05):
    predictions = make_predictions(val, val_candidates, threshold)
    score = macro_f1(val, predictions)
    print(f'{threshold:.2f}: {score:.4f}')
    if score > best_score:
        best_score = score
        best_threshold = threshold
print('Лучший порог:', round(best_threshold, 2), 'F1:', round(best_score, 4))

# 10. Итоговый файл для отправки
test_predictions = make_predictions(test, test_candidates, best_threshold)
answer = pd.DataFrame({'chat_id': test['chat_id'], 'target_price': test_predictions})
answer['target_price'] = answer['target_price'].str.strip().str.rstrip('.,')
answer.to_csv('answer.csv', index=False, encoding='utf-8')
print('\nФайл answer.csv создан!')
print(answer.head(20).to_string(index=False))
print('Количество строк:', len(answer))
print('Количество NONE:', (answer['target_price'] == 'NONE').sum())
