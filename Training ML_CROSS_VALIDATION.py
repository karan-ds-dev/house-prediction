import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import root_mean_squared_error

from sklearn.model_selection import cross_val_score#cross validation ke liye import kr rkha hai


# from sklearn.preprocessing import OrdinalEncoder  # Uncomment if you prefer ordinal


housing = pd.read_csv('house_pricesing.csv')
# print(df)


housing['income_cat'] = pd.cut( housing['median_income'] , bins=[0, 1.5, 3.0, 4.5, 6.0 , np.inf] , labels=[1,2,3,4,5])


# separating the train_set and test_set  equally


split = StratifiedShuffleSplit(n_splits=1 , test_size=0.2 , random_state=42)

for train_index , test_index in split.split(housing, housing['income_cat']):
   strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
   strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)


housing = strat_train_set.copy()

# 3. Separate predictors and labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)
# print(housing)


# 4. Separate numerical and categorical columns
num_attribs = housing.drop('ocean_proximity' , axis=1).columns.tolist()
cat_attribs = ['ocean_proximity']
# print(cat_attribs)

# 5. Pipelines
# Numerical pipeline
num_pipeline = Pipeline([('imputer',SimpleImputer(strategy='median'))
                         ,('scaler',StandardScaler()) ])


cat_pipeline = Pipeline([
    # ("ordinal", OrdinalEncoder())  # Use this if you prefer ordinal encoding
    ("onehot", OneHotEncoder(handle_unknown="ignore"))# handle_unknown ye ane wale data me kuch ager extra ho to usse zero se denot krta ha catefories me 
])
 

# Full pipeline

full_pipelin = ColumnTransformer([('num',num_pipeline, num_attribs), ('cat', cat_pipeline, cat_attribs)])

# 6. Transform the data
housing_prepared = full_pipelin.fit_transform(housing)

# housing_prepared is now a NumPy array ready for training
print(housing_prepared.shape)


# train the model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_pred = lin_reg.predict(housing_prepared)
# lin_rmse = root_mean_squared_error(housing_labels,lin_pred)

lin_rmse = -cross_val_score(lin_reg, housing_prepared, housing_labels , scoring='neg_root_mean_squared_error', cv=10)

print(f"dady's error lin_rmse  {pd.Series(lin_rmse).describe()}")

# Train the  Decisiontree model 
decisi_tree = DecisionTreeRegressor()
decisi_tree.fit(housing_prepared, housing_labels)
decisi_pred = decisi_tree.predict(housing_prepared)

decisi_rmse = -cross_val_score(decisi_tree, housing_prepared, housing_labels , scoring='neg_root_mean_squared_error', cv=10)

print(f"dady's error lin_rmse  {pd.Series(decisi_rmse).describe()}")


# Train the Randomforest model 
random_forest = RandomForestRegressor()
random_forest.fit(housing_prepared, housing_labels)
random_pred = random_forest.predict(housing_prepared)

random_rmse = -cross_val_score(random_forest, housing_prepared, housing_labels , scoring='neg_root_mean_squared_error', cv=10)

print(f"dady's error lin_rmse  {pd.Series(random_rmse).describe()}")


print()
print('daddy sound baby')