import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv('data.csv')

X = df.drop('salary', axis=1)
y = df['salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_features = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
numerical_features = ['experience_years', 'skills_count', 'certifications']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numerical_features)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Середня помилка (MAE): {mae:.2f} $")
print(f"Точність моделі (R2 Score): {r2:.2f}")

my_data = {
    'job_title': ['Software Engineer'],
    'experience_years': [0],
    'education_level': ['High School'],
    'skills_count': [3],
    'industry': ['Technology'],
    'company_size': ['Medium'],
    'location': ['Canada'],
    'remote_work': ['Hybrid'],
    'certifications': [0]
}

my_df = pd.DataFrame(my_data)

my_salary = model.predict(my_df)

print(f"Ваша потенційна місячна зарплата: {(my_salary[0])/12:,.2f}")