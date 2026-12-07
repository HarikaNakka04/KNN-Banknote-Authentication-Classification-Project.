
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Page configuration
st.set_page_config(
    page_title="KNN Banknote Classification",
    page_icon="💵",
    layout="wide"
)

st.title("💵 Banknote Authentication")
st.subheader("K-Nearest Neighbors Binary Classification")

st.write(
    "Predict whether a banknote is Genuine or Forged "
    "using the KNN classification algorithm."
)

# Load dataset
@st.cache_data
def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt"

    columns = [
        'Variance',
        'Skewness',
        'Curtosis',
        'Entropy',
        'Class'
    ]

    data = pd.read_csv(url, names=columns)

    data = data.drop_duplicates()

    return data


try:
    data = load_data()

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


# Dataset overview
st.header("1. Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", len(data))
col2.metric("Total Features", 4)
col3.metric("Target Classes", data['Class'].nunique())

with st.expander("View Dataset"):
    st.dataframe(data.head(10))

with st.expander("View Class Distribution"):
    st.write(data['Class'].value_counts())


# Separate features and target
X = data.drop('Class', axis=1)
y = data['Class']


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Distance metrics
st.header("2. Distance Metric Comparison")

metrics = {
    "Minkowski": {
        "metric": "minkowski",
        "params": {"p": 2}
    },
    "Manhattan": {
        "metric": "manhattan",
        "params": {}
    },
    "Hamming": {
        "metric": "hamming",
        "params": {}
    },
    "Chebyshev": {
        "metric": "chebyshev",
        "params": {}
    }
}

results = {}
models = {}

for name, config in metrics.items():

    model = KNeighborsClassifier(
        n_neighbors=5,
        metric=config["metric"],
        algorithm="brute",
        **config["params"]
    )

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions) * 100

    results[name] = accuracy
    models[name] = model


accuracy_df = pd.DataFrame({
    "Distance Metric": list(results.keys()),
    "Accuracy (%)": list(results.values())
})

st.dataframe(
    accuracy_df.style.format({"Accuracy (%)": "{:.2f}"}),
    use_container_width=True
)


# Accuracy chart
fig, ax = plt.subplots(figsize=(9, 4))

ax.bar(
    accuracy_df["Distance Metric"],
    accuracy_df["Accuracy (%)"]
)

ax.set_title("KNN Distance Metric Accuracy Comparison")
ax.set_xlabel("Distance Metric")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

st.pyplot(fig)


# Select model
best_metric = max(results, key=results.get)

st.success(
    f"Best accuracy in this comparison: {best_metric} "
    f"({results[best_metric]:.2f}%)"
)


# User model selection
st.header("3. Select KNN Distance Metric")

selected_metric = st.selectbox(
    "Choose Distance Metric",
    list(metrics.keys())
)

selected_model = models[selected_metric]

st.write(
    f"Selected Model Accuracy: "
    f"{results[selected_metric]:.2f}%"
)


# Prediction
st.header("4. Predict New Banknote")

col1, col2 = st.columns(2)

with col1:
    variance = st.number_input(
        "Variance",
        value=2.5,
        format="%.4f"
    )

    skewness = st.number_input(
        "Skewness",
        value=6.0,
        format="%.4f"
    )

with col2:
    curtosis = st.number_input(
        "Curtosis",
        value=-1.5,
        format="%.4f"
    )

    entropy = st.number_input(
        "Entropy",
        value=0.2,
        format="%.4f"
    )


if st.button("Predict Banknote", type="primary"):

    new_data = pd.DataFrame({
        "Variance": [variance],
        "Skewness": [skewness],
        "Curtosis": [curtosis],
        "Entropy": [entropy]
    })

    new_data_scaled = scaler.transform(new_data)

    prediction = selected_model.predict(new_data_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success("The banknote is Genuine.")

    else:
        st.error("The banknote is Forged.")

    st.write("Predicted Class:", prediction)


# Confusion matrix
st.header("5. Confusion Matrix")

selected_predictions = selected_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, selected_predictions)

st.write(
    pd.DataFrame(
        cm,
        index=["Actual Genuine", "Actual Forged"],
        columns=["Predicted Genuine", "Predicted Forged"]
    )
)

st.caption(
    "Note: Hamming distance is included for assignment comparison, "
    "although it is primarily intended for categorical or binary-valued "
    "features rather than continuous measurements."
)

st.markdown("---")
st.write("KNN Banknote Authentication | Machine Learning Project")
