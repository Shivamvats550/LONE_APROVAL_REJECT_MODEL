import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(r"C:\Users\shiva\OneDrive\Desktop\Pythan+project\Lone Aproval or Reject model\realistic_loan_data_download.csv")


"""
 print(df)

# understand data set 

print("data set shape:")
print(f"rows:{df.shape[0]},columns{df.shape[1]}")

print("data info")
print(df.info())

print("summery statics")
print(df.describe(include="all"))

print(" missing value")
print(df.isnull().sum())
"""
# Features and Target
features = ["person_age", "person_gender", "person_education", "person_emp_exp", "person_home_ownership", "person_income", "loan_amnt", "loan_intent", "cb_person_cred_hist_length", "credit_score"]


# Label Encoding (Convert string to numeric)
label_encoders = {}
categorical_cols = ["person_gender", "person_education", "person_home_ownership", "loan_intent"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Scaling the data
scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# Train-Test Split
X = df[features]
y = df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model with Class Weight to handle imbalance 
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


print("\n----------- Predict Your Result -------------")

try:
    user_input = {
        "person_age": float(input("Enter your Age: ")),
        "person_gender": input("Enter your Gender (male/female): "),
        "person_education": input("Enter your Education (High School/Graduate/etc.): "),
        "person_emp_exp": float(input("Enter your Employment Experience in years: ")),
        "person_home_ownership": input("Enter your Home Ownership (OWN/RENT/MORTAGE): "),
        "person_income": float(input("Enter your Annual Income: ")),
        "loan_amnt": float(input("Enter Loan Amount: ")),
        "loan_intent": input("Enter Loan Intent (EDUCATION/PERSONAL/HOME/etc.): "),
        "cb_person_cred_hist_length": float(input("Enter Credit History Length: ")),
        "credit_score": float(input("Enter Credit Score: "))
    }

    # Convert to DataFrame
    user_df = pd.DataFrame([user_input])

    # Apply same label encoding to user data
    for col in categorical_cols:
        user_df[col] = label_encoders[col].transform(user_df[col].astype(str))

    # Apply scaling for user input
    user_df[features] = scaler.transform(user_df[features])

    # Predict user's loan approval
    user_prediction = model.predict(user_df)
    result = "LOAN APPROVED" if user_prediction[0] == 1 else " LOAN REJECTED"
    print(f"\nPrediction Based on Your Input: {result}")

except Exception as e:
    print("Error while predicting:", e)
