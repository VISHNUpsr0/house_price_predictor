# House Price Predictor

A learning-focused machine learning project that predicts residential house prices using selected features from the Kaggle **House Prices: Advanced Regression Techniques** dataset.

The project demonstrates a complete regression workflow, including data exploration, preprocessing, feature engineering, model training, cross-validation, evaluation, manual input prediction, and data visualization.

> This project is created for learning and portfolio demonstration. It is not intended for real-world property valuation.

---

## Project Overview

The model predicts the sale price of a house using features such as:

- Living area
- Number of bedrooms
- Number of bathrooms
- House age
- Overall quality
- Garage capacity
- Basement area
- Neighborhood

The project currently uses a **Linear Regression** model from Scikit-learn.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

## Project Structure

```text
house-price-predictor/
├── data/
│   └── train.csv
├── images/
│   └── house_price_analysis.png
├── src/
│   └── model.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Dataset

This project uses the Kaggle **House Prices: Advanced Regression Techniques** dataset.

The dataset contains residential property information from Ames, Iowa.

The target variable is:

- `SalePrice` — final sale price of the house

Download the dataset from Kaggle and place the training file inside:

```text
data/train.csv
```

The dataset is not created or owned by this project. Refer to Kaggle for the original source and usage conditions.

---

## Features Used

| Feature | Description |
|---|---|
| `GrLivArea` | Above-ground living area in square feet |
| `BedroomAbvGr` | Number of bedrooms above ground |
| `FullBath` | Number of full bathrooms |
| `HouseAge` | Age of the house |
| `OverallQual` | Overall material and finish quality from 1 to 10 |
| `GarageCars` | Garage capacity measured in number of cars |
| `TotalBsmtSF` | Total basement area in square feet |
| `Neighborhood` | Encoded neighborhood category |

The prediction target is `SalePrice`.

---

## Machine Learning Workflow

The project performs the following steps:

1. Loads the housing dataset
2. Displays the dataset shape and first rows
3. Checks missing values
4. Selects relevant columns
5. Removes rows with missing values
6. Encodes the `Neighborhood` column
7. Creates the `HouseAge` feature
8. Splits the data into training and testing sets
9. Trains a Linear Regression model
10. Evaluates the model
11. Performs five-fold cross-validation
12. Accepts custom house details from the user
13. Predicts the price of the custom house
14. Generates and saves analysis charts

---

## Model

The project uses Scikit-learn's Linear Regression model:

```python
LinearRegression()
```

The dataset is divided into:

- 80% training data
- 20% testing data

The split uses:

```python
random_state=42
```

This makes the train-test split reproducible.

---

## Evaluation Metrics

### R² Score

The R² score measures how much variation in house prices is explained by the model. A value closer to `1` generally indicates a better fit.

### Root Mean Squared Error

RMSE measures the average prediction error in the same unit as the target price. A lower RMSE usually indicates better prediction performance.

### Five-Fold Cross-Validation

The model is trained and evaluated across five different data splits. The project displays:

- Mean cross-validation R² score
- Cross-validation standard deviation

---

## Visualizations

The project generates four charts:

1. Actual price versus predicted price
2. Sale-price distribution
3. Living area versus sale price
4. Overall quality versus average sale price

The generated chart is saved as:

```text
images/house_price_analysis.png
```

![House Price Analysis](images/house_price_analysis.png)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/house-price-predictor.git
```

Move into the project directory:

```bash
cd house-price-predictor
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Requirements

The `requirements.txt` file should contain:

```text
pandas
numpy
matplotlib
scikit-learn
```

---

## Running the Project

Make sure `train.csv` is placed inside:

```text
data/train.csv
```

Run the project from the root directory:

```bash
python src/model.py
```

The program will:

- Load and prepare the dataset
- Train the Linear Regression model
- Display model evaluation results
- Ask for custom house details
- Predict the custom house price
- Generate and save analysis charts

---

## Example Input

```text
Enter living area in square feet (example: 1800): 1800
Enter number of bedrooms (example: 3): 3
Enter number of full bathrooms (example: 2): 2
Enter house age in years (example: 10): 10
Enter overall quality from 1 to 10 (example: 7): 7
Enter garage capacity in number of cars (example: 2): 2
Enter basement area in square feet (example: 900): 900
Enter neighborhood encoded value (example: 5): 5
```

Example output:

```text
Predicted price: $210,000
```

The actual prediction depends on the trained model and entered values.

---

## Current Limitations

- The model uses only a subset of the available dataset features.
- Linear Regression may not capture complex nonlinear relationships.
- The `Neighborhood` column is label-encoded, which introduces an artificial numerical order.
- The program currently asks for an encoded neighborhood value rather than the neighborhood name.
- Feature coefficients are affected by differences in feature scale.
- Predictions are specific to the Ames housing dataset.
- The model should not be treated as a professional real-estate valuation tool.

---

## Future Improvements

- Replace `LabelEncoder` with one-hot encoding
- Use a Scikit-learn preprocessing pipeline
- Standardize numerical features
- Compare Linear Regression with Random Forest
- Compare Linear Regression with Gradient Boosting
- Add Mean Absolute Error
- Apply hyperparameter tuning
- Use log transformation for `SalePrice`
- Save the trained model using Joblib
- Accept actual neighborhood names from users
- Add proper input validation
- Build a Streamlit web application
- Deploy the application online

---

## Disclaimer

This project is intended for educational and portfolio purposes only.

The predicted prices are based on historical data from the Ames housing dataset and should not be used for financial, investment, or real-estate decisions.

---

## Author

**Vishnu P**

Computer Science graduate interested in Machine Learning, Artificial Intelligence, and real-world software development.