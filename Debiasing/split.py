import pandas as pd
from sklearn.model_selection import train_test_split

def split_statewise(df, train_ratio=0.7, seed=42):
    train_rows, test_rows = [], []

    # Split inside each state
    for state, state_df in df.groupby("state"):
        train_df, test_df = train_test_split(
            state_df,
            train_size=train_ratio,
            random_state=seed,
            shuffle=True
        )
        train_rows.append(train_df)
        test_rows.append(test_df)

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df = pd.concat(test_rows).reset_index(drop=True)

    return train_df, test_df


# Example usage
df = pd.read_csv("faces_metadata.csv")  # already has image_path, gender, state, captions
train_df, test_df = split_statewise(df, train_ratio=0.7)

print("Train size:", len(train_df))
print("Test size:", len(test_df))

train_df.to_csv("faces_train.csv", index=False)
test_df.to_csv("faces_test.csv", index=False)
