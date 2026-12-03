import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB

# Вхідні дані з таблиці Завдання 2 (14 днів)
data = [
    ['Sunny', 'High', 'Weak', 'No'],
    ['Sunny', 'High', 'Strong', 'No'],
    ['Overcast', 'High', 'Weak', 'Yes'],
    ['Rain', 'High', 'Weak', 'Yes'],
    ['Rain', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'Normal', 'Strong', 'No'],
    ['Overcast', 'Normal', 'Strong', 'Yes'],
    ['Sunny', 'High', 'Weak', 'No'],
    ['Sunny', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'Normal', 'Weak', 'Yes'],
    ['Sunny', 'Normal', 'Strong', 'Yes'],
    ['Overcast', 'High', 'Strong', 'Yes'],
    ['Overcast', 'Normal', 'Weak', 'Yes'],
    ['Rain', 'High', 'Strong', 'No']
]

df = pd.DataFrame(data, columns=['Outlook', 'Humidity', 'Wind', 'Play'])

# 1. Побудова частотних таблиць
print("=== ЧАСТОТНІ ТАБЛИЦІ ===")
for col in ['Outlook', 'Humidity', 'Wind']:
    print(f"\nАтрибут: {col}")
    print(pd.crosstab(df[col], df['Play']))

# Умови для Варіанту 6 (група 1, 6, 11)
condition = {'Outlook': 'Overcast', 'Humidity': 'High', 'Wind': 'Weak'}
print("\n=== РОЗРАХУНОК ЗА ТЕОРЕМОЮ БАЙЄСА (ВАРІАНТ 6) ===")
print("Умови:", condition)

# 2. Прямий розрахунок ймовірностей за формулою з методички
total = len(df)
p_yes = len(df[df['Play'] == 'Yes']) / total
p_no = len(df[df['Play'] == 'No']) / total

likelihood_yes = p_yes
likelihood_no = p_no

for feature, value in condition.items():
    p_feat_given_yes = len(df[(df[feature] == value) & (df['Play'] == 'Yes')]) / len(df[df['Play'] == 'Yes'])
    p_feat_given_no = len(df[(df[feature] == value) & (df['Play'] == 'No')]) / len(df[df['Play'] == 'No'])
    likelihood_yes *= p_feat_given_yes
    likelihood_no *= p_feat_given_no

# Нормалізація ймовірностей
prob_yes = likelihood_yes / (likelihood_yes + likelihood_no)
prob_no = likelihood_no / (likelihood_yes + likelihood_no)

print(f"Ненормалізована P(Yes | X) = {likelihood_yes:.4f}")
print(f"Ненормалізована P(No | X)  = {likelihood_no:.4f}")
print(f"Нормалізована ймовірність Play = Yes: {prob_yes:.2%}")
print(f"Нормалізована ймовірність Play = No:  {prob_no:.2%}")

# 3. Перевірка за допомогою CategoricalNB зі згладжуванням Лапласа (alpha=1.0)
encoder = OrdinalEncoder()
X_encoded = encoder.fit_transform(df[['Outlook', 'Humidity', 'Wind']])
y = df['Play']

model = CategoricalNB(alpha=1.0)
model.fit(X_encoded, y)

test_df = pd.DataFrame([condition])
test_encoded = encoder.transform(test_df)
probs_sklearn = model.predict_proba(test_encoded)[0]
prediction = model.predict(test_encoded)[0]

print("\n=== ПЕРЕВІРКА ЧЕРЕЗ SCIKIT-LEARN (CategoricalNB, alpha=1) ===")
print(f"Ймовірність No:  {probs_sklearn[0]:.2%}")
print(f"Ймовірність Yes: {probs_sklearn[1]:.2%}")
print(f"Підсумковий прогноз: Матч відбудеться -> {prediction}")