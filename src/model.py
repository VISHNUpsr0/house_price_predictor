import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore",category=FutureWarning)





df=pd.read_csv("../data/train.csv")
print(f"shape:{df.shape}")
print("\nFirst Look")
print(df.head())


print("\nmissing values(top 10)")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\nsales price stats")
print(df["SalePrice"].describe())



cols = ["GrLivArea", "BedroomAbvGr", "FullBath",
        "YearBuilt", "OverallQual", "GarageCars",
        "TotalBsmtSF", "Neighborhood", "SalePrice"]

df=df[cols].dropna()

le=LabelEncoder()
df["Neighborhood"]=le.fit_transform(df["Neighborhood"])


df["HouseAge"]=2024-df["YearBuilt"]
df["TotalBath"]=df["FullBath"]
df["pricepersqrt"]=df["SalePrice"]/df["GrLivArea"]
print("\nAfter feature engineering")
print(df.shape)





features = ["GrLivArea", "BedroomAbvGr", "FullBath",
            "HouseAge", "OverallQual", "GarageCars",
            "TotalBsmtSF", "Neighborhood"]


X=df[features]
Y=df["SalePrice"]

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)


model=LinearRegression()
model.fit(X_train,Y_train)


prediction=model.predict(X_test)
r2=r2_score(Y_test,prediction)
rmse=np.sqrt(mean_squared_error(Y_test,prediction))


cv_score=cross_val_score(model,X,Y,cv=5,scoring="r2")



print("\n" + "="*45)
print("HOUSE PRICE PREDICTOR RESULT")
print("="*45)
print(f"R² Score:{r2:.4f}")
print(f"Rmse:{rmse:,.0f}")
print(f"C V Mean R²{cv_score.mean():.4f}")
print(f"CV std dev:{cv_score.std():.4f}")



print("\n  📊 Feature Importance:")
for feat,coef in sorted(zip(features,model.coef_), key=lambda x :abs(x[1]),reverse=True):
    print(f"{feat:15s}:{coef:.2f}")



gr_liv_area = float(input("Enter living area in square feet (example: 1800): "))
bedrooms = int(input("Enter number of bedrooms (example: 3): "))
full_bath = int(input("Enter number of full bathrooms (example: 2): "))
house_age = int(input("Enter house age in years (example: 10): "))
overall_quality = int(input("Enter overall quality from 1 to 10 (example: 7): "))
garage_cars = int( input("Enter garage capacity in number of cars (example: 2): "))
basement_area = float(input("Enter basement area in square feet (example: 900): "))
neighborhood = int(input("Enter neighborhood encoded value (example: 5): "))

custom_house = pd.DataFrame({
    "GrLivArea": [gr_liv_area],
    "BedroomAbvGr": [bedrooms],
    "FullBath": [full_bath],
    "HouseAge": [house_age],
    "OverallQual": [overall_quality],
    "GarageCars": [garage_cars],
    "TotalBsmtSF": [basement_area],
    "Neighborhood": [neighborhood]
})

print("\nEntered house details:")
print(custom_house)



predicted_price=model.predict(custom_house)[0]
print(f"Custom House prediction")
print(f"predicted price :₹{predicted_price:,.0f}")


fig,axes=plt.subplots(2,2,figsize=(14,10))
fig.suptitle("House  price predictor analysis",fontsize=16,fontweight="bold")

axes[0,0].scatter(Y_test,prediction,alpha=0.5,color="blue")
axes[0,0].plot([Y_test.min(),Y_test.max()],
                [Y_test.min(),Y_test.max()],'r--')
axes[0,0].set_title("actual vs predicted prices")
axes[0,0].set_xlabel("actual price(₹)")
axes[0,0].set_ylabel("predicted price(₹)")


axes[0,1].hist(df["SalePrice"],bins=30,color="green",edgecolor="black")
axes[0,1].set_title("Sale Price Distribution")
axes[0,1].set_xlabel("price(₹)")

axes[1,0].scatter(df["GrLivArea"],df["SalePrice"],alpha=0.3,color="orange")
axes[1,0].set_title("Living area vs Sale price")
axes[1,0].set_xlabel("Living Area(sqft) ")
axes[1,0].set_ylabel("Sale Price(₹)")


quality_price=df.groupby("OverallQual")["SalePrice"].mean()
axes[1,1].bar(quality_price.index,quality_price.values,color="purple")
axes[1,1].set_title("Overall Quality vs Avg price")
axes[1,1].set_xlabel("Quality rating")
axes[1,1].set_ylabel("Avg price(₹)")

plt.tight_layout()
plt.savefig("../images/house_price_analysis.png")
plt.show()
print("\n✅ Analysis complete! Chart saved.")