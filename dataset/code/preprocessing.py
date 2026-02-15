import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess():
    print("\n Loading dataset...")

    df = pd.read_csv("heart.csv")

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Split features and target
    X = df.drop("target", axis=1)
    y = df["target"]

    print("\n Splitting dataset into train and test...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
       
    )

    print("Train-Test Split Done!")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    print("\n Applying StandardScaler...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Preprocessing completed successfully!\n")

    return X_train_scaled, X_test_scaled, y_train, y_test


#  IMPORTANT: This will run the function
if __name__ == "__main__":
    load_and_preprocess()
