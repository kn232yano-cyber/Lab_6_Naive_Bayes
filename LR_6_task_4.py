import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Завантаження даних за посиланням із методички
url = "https://raw.githubusercontent.com/susanli2016/Machine-Learning-with-Python/master/data/renfe_small.csv"
df = pd.read_csv(url)

print("=== ПЕРШІ 5 РЯДКІВ ДАТАСЕТУ ===")
print(df.head())
print("\nРозмірність початкового набору:", df.shape)

# 2. Очищення даних від пропусків
features = ['origin', 'destination', 'train_type', 'train_class', 'fare']
df_clean = df[features + ['price']].dropna().copy()
print("Розмірність після видалення пропусків:", df_clean.shape)

# 3. Дискретизація ціни на 3 цінові категорії (Low, Medium, High)
df_clean['price_category'] = pd.qcut(df_clean['price'], q=3, labels=['Low', 'Medium', 'High'])
print("\n=== РОЗПОДІЛ КВИТКІВ ЗА ЦІНОВИМИ КАТЕГОРІЯМИ ===")
print(df_clean['price_category'].value_counts())

# 4. Кодування категоріальних ознак та розбиття на train/test
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
X = encoder.fit_transform(df_clean[features])
y = df_clean['price_category']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Навчання наївного байєсівського класифікатора
model = CategoricalNB()
model.fit(X_train, y_train)

# 6. Прогнозування та оцінка якості
y_pred = model.predict(X_test)
print("\n=== РЕЗУЛЬТАТИ БАЙЄСІВСЬКОЇ КЛАСИФІКАЦІЇ ===")
print(f"Accuracy (точність): {accuracy_score(y_test, y_pred):.2%}")
print("\nЗвіт класифікації:\n")
print(classification_report(y_test, y_pred))