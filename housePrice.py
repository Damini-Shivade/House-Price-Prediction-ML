import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("house_pricing_sample_data.csv")
print(f'{df} \n\n')

print(df.describe(),'\n\n')

#Handling Missing values
print('Missing Values : \n',df.isnull().sum())
print('Percentage : \n', (df.isnull().mean()*100).round(1))


df['Square_Feet'] = df['Square_Feet'].fillna(df['Square_Feet'].median())
df['Bedrooms'] = df['Bedrooms'].fillna(df['Bedrooms'].median())
df['Age_Years'] = df['Age_Years'].fillna(df['Age_Years'].median())
df['Location'] = df['Location'].fillna(df['Location'].mode()[0])

print('\n\n', df,'\n\n')
print('Missing Values : \n',df.isnull().sum())
print('Percentage : \n', (df.isnull().mean()*100).round(1))

#Encoded
df = pd.get_dummies(df, columns=['Location'], dtype=int)
print('\n\n', df)

#Featuring Scaling
scale = StandardScaler()

#model
model = LinearRegression()

x = df.drop('Price_USD', axis=1)
y = df[['Price_USD']]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

x_train[['Square_Feet','Bedrooms','Age_Years',]] = scale.fit_transform(x_train[['Square_Feet','Bedrooms','Age_Years',]])
x_test[['Square_Feet','Bedrooms','Age_Years',]] = scale.transform(x_test[['Square_Feet','Bedrooms','Age_Years',]])

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print(f'\n\nPredicted Prices : \n{y_pred}')
print(f'\n\nActaul Prices : \n{y_test.values}')

print('\n\n\n')

print("\nModel Evaluation")

print("MAE:", mean_absolute_error(y_test, y_pred))

print("MSE:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)