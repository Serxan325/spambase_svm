from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC

spambase = fetch_ucirepo(id=94) 

X = spambase.data.features
y = spambase.data.targets.iloc[:, 0]

numeric_cols = X.select_dtypes(include="number").columns
categorical_cols = X.select_dtypes(exclude="number").columns

numeric_prep = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

categorical_prep = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

prep = ColumnTransformer([
    ("numerical", numeric_prep, numeric_cols),
    ("categorical", categorical_prep, categorical_cols)
])

model = make_pipeline(prep, SVC(kernel="rbf", C=1.0))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model.fit(X_train, y_train)

print(model.predict(X_test.iloc[[1]]))
print(y_test.iloc[[1]])

print(f"Test accuracy: {model.score(X_test, y_test)}")
