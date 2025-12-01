import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC # import model

# Load the Excel file
file_path = 'Classification iris.xlsx'  # Replace with your Excel file path
df = pd.read_excel(file_path)


trained_rows = pd.concat([df.iloc[0:35, 1:5], df.iloc[50:85, 1:5], df.iloc[100:135, 1:5]])
trained_rows.reset_index(drop=True, inplace=True)
train_x = trained_rows.to_numpy()
trained_rows = pd.concat([df.iloc[0:35, -1], df.iloc[50:85, -1], df.iloc[100:135, -1]])
trained_rows.reset_index(drop=True, inplace=True)
train_y = trained_rows.to_numpy()

# Use LabelEncoder to convert string labels to numbers
label_encoder = LabelEncoder()
train_y = label_encoder.fit_transform(train_y)


test_rows = pd.concat([df.iloc[35:50, 1:5], df.iloc[85:100, 1:5], df.iloc[135:150, 1:5]])
test_rows.reset_index(drop=True, inplace=True)
test_x = test_rows.to_numpy()
test_rows = pd.concat([df.iloc[35:50, -1], df.iloc[85:100, -1], df.iloc[135:150, -1]])
test_rows.reset_index(drop=True, inplace=True)
test_y = test_rows.to_numpy()
label_encoder = LabelEncoder()
test_y = label_encoder.fit_transform(test_y)

print(train_x)
print(test_x)

C = 1e5
svm_model = SVC(kernel='linear', C=C)
svm_model.fit(train_x, train_y)

# Predict on the training and testing sets
y_train_pred = svm_model.predict(train_x)
y_test_pred = svm_model.predict(test_x)

# Calculate classification errors
train_error = np.mean(y_train_pred != train_y)
test_error = np.mean(y_test_pred != test_y)

# Output the total training and testing error
print(f'Total Training Error: {train_error:.2f}')
print(f'Total Testing Error: {test_error:.2f}')



print("class setosa")

first_class = test_y[0]

# Encode the labels
encoded_y_test = np.where(test_y == first_class, 0, 1)


first_class = train_y[0]

# Encode the labels
encoded_y_train = np.where(train_y == first_class, 0, 1)

C = 1e5
svm_model = SVC(kernel='linear', C=C)
svm_model.fit(train_x, encoded_y_train)

# Predict on the training and testing sets
y_train_pred = svm_model.predict(train_x)
y_test_pred = svm_model.predict(test_x)

train_error = np.mean(y_train_pred != encoded_y_train)
test_error = np.mean(y_test_pred != encoded_y_test)


# Output the total training and testing error
print(f'Training Error: {train_error:.2f}')
print(f'Testing Error: {test_error:.2f}')

w = svm_model.coef_[0]
b = svm_model.intercept_[0]
print(f'Weight Vector w: {w}')
print(f'Bias b: {b}')


support_indices = svm_model.support_
print(f'Indices of Support Vectors: {support_indices}')


print("class versicolor")

first_class = test_y[15]

# Encode the labels
encoded_y_test = np.where(test_y == first_class, 0, 1)


first_class = train_y[50]

# Encode the labels
encoded_y_train = np.where(train_y == first_class, 0, 1)

C = 1e5
svm_model = SVC(kernel='linear', C=C)
svm_model.fit(train_x, encoded_y_train)

# Predict on the training and testing sets
y_train_pred = svm_model.predict(train_x)
y_test_pred = svm_model.predict(test_x)

train_error = np.mean(y_train_pred != encoded_y_train)
test_error = np.mean(y_test_pred != encoded_y_test)


# Output the total training and testing error
print(f'Training Error: {train_error:.2f}')
print(f'Testing Error: {test_error:.2f}')

w = svm_model.coef_[0]
b = svm_model.intercept_[0]
print(f'Weight Vector w: {w}')
print(f'Bias b: {b}')


support_indices = svm_model.support_
print(f'Indices of Support Vectors: {support_indices}')


print("class virginica")

first_class = test_y[30]

# Encode the labels
encoded_y_test = np.where(test_y == first_class, 0, 1)


first_class = train_y[100]

# Encode the labels
encoded_y_train = np.where(train_y == first_class, 0, 1)

C = 1e5
svm_model = SVC(kernel='linear', C=C)
svm_model.fit(train_x, encoded_y_train)

# Predict on the training and testing sets
y_train_pred = svm_model.predict(train_x)
y_test_pred = svm_model.predict(test_x)

train_error = np.mean(y_train_pred != encoded_y_train)
test_error = np.mean(y_test_pred != encoded_y_test)


# Output the total training and testing error
print(f'Training Error: {train_error:.2f}')
print(f'Testing Error: {test_error:.2f}')

w = svm_model.coef_[0]
b = svm_model.intercept_[0]
print(f'Weight Vector w: {w}')
print(f'Bias b: {b}')


support_indices = svm_model.support_
print(f'Indices of Support Vectors: {support_indices}')


print("Linear separable classes: setosa")



