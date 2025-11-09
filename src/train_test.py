import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression #y = w*x + b
from sklearn.metrics import mean_squared_error, r2_score

# Daten laden
df = pd.read_csv("../data/study_scores.csv")



# Features (X) und Ziel (y) festlegen
X = df[["study_hours"]]
y = df["score"]

"""plt.scatter(x = df["study_hours"], y = df["score"], color = "blue")
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Study Hours vs Score")
plt.tight_layout()
plt.show()"""

# Train/Test-Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, train_size=0.8, random_state=42
)

#Modell initialisieren und trainieren
model = LinearRegression()
model.fit(X_train, y_train)
print(model.coef_)
print(model.intercept_)

# Vorhersage
y_pred = model.predict(X_test)
#print(y_test.tolist())
#print(y_pred)

# Metriken
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"w = {model.coef_[0]:.3f}")
print(f"b = {model.intercept_:.3f}")
print(f"MSE = {mse:.3f}") #wurzel von dem: punktabweichung
print(f"R² = {r2:.3f}")

# Visualisierung
plt.scatter(df["study_hours"], df["score"], color="blue", label="Echt")
x = plt.plot(X_test, y_pred, color="red", label="Vorhersage")
plt.xlabel("study_hours")
plt.ylabel("score")
plt.legend()
plt.tight_layout()
plt.show()
