# Dataset Information

## Credit Card Fraud Detection Dataset

**Note:** The `creditcard.csv` file (144MB) is not included in the git repository to keep repository size manageable.

### Download the Dataset

**Option 1: Kaggle** (Recommended)
1. Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. Download `creditcard.csv`
3. Place it in the project root directory

**Option 2: Direct Download**
```bash
# Using Kaggle API (if configured)
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip
```

### Dataset Statistics

- **Total Transactions:** 284,807
- **Fraudulent Transactions:** 492 (0.172%)
- **Legitimate Transactions:** 284,315 (99.828%)
- **Features:** 30 (Time, V1-V28, Amount)
- **File Size:** 143.84 MB

### Features

- `Time`: Seconds elapsed between this transaction and the first transaction
- `V1-V28`: PCA-transformed features (anonymized for privacy)
- `Amount`: Transaction amount
- `Class`: Target variable (1 = fraud, 0 = legitimate)

### Citation

If you use this dataset in your research, please cite:

```
Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
Calibrating Probability with Undersampling for Unbalanced Classification.
In Symposium on Computational Intelligence and Data Mining (CIDM),
IEEE, 2015
```

### License

The dataset is made available under the DbCL v1.0 license.
