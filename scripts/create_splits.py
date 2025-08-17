import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json

def create_deepfashion_splits(data_dir: str, train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15):
    """
    Create proper train/validation/test splits for DeepFashion dataset
    """
    print("Creating DeepFashion dataset splits...")
    
    # Load the main CSV file
    csv_path = os.path.join(data_dir, "labels_front.csv")
    df = pd.read_csv(csv_path)
    
    print(f"Total samples: {len(df)}")
    print(f"Product types: {df['product_type'].nunique()}")
    
    # Create stratified splits based on product_type
    train_df, temp_df = train_test_split(
        df, 
        test_size=(val_ratio + test_ratio), 
        stratify=df['product_type'],
        random_state=42
    )
    
    # Split the remaining data into validation and test
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio_adjusted),
        stratify=temp_df['product_type'],
        random_state=42
    )
    
    print(f"Train samples: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Validation samples: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test samples: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
    
    # Save splits
    train_df.to_csv(os.path.join(data_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(data_dir, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(data_dir, "test_split.csv"), index=False)
    
    # Create balanced test split for FITB evaluation
    create_balanced_test_split(test_df, data_dir)
    
    print("Splits saved successfully!")
    
    return train_df, val_df, test_df

def create_balanced_test_split(test_df, data_dir):
    """
    Create a balanced test split for FITB evaluation
    """
    print("Creating balanced test split for FITB...")
    
    # Sample equal number of items per product type for balanced evaluation
    min_samples_per_type = test_df['product_type'].value_counts().min()
    balanced_test = []
    
    for product_type in test_df['product_type'].unique():
        type_samples = test_df[test_df['product_type'] == product_type]
        if len(type_samples) >= min_samples_per_type:
            balanced_samples = type_samples.sample(n=min_samples_per_type, random_state=42)
            balanced_test.append(balanced_samples)
    
    balanced_test_df = pd.concat(balanced_test, ignore_index=True)
    
    print(f"Balanced test samples: {len(balanced_test_df)}")
    print(f"Product types in balanced test: {balanced_test_df['product_type'].nunique()}")
    
    # Save balanced test split
    balanced_test_df.to_csv(os.path.join(data_dir, "test_balanced_split.csv"), index=False)
    
    return balanced_test_df

def main():
    """Main function to create splits"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    
    args = parser.parse_args()
    
    # Create splits
    train_df, val_df, test_df = create_deepfashion_splits(
        args.data_dir,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio
    )

if __name__ == "__main__":
    main() 