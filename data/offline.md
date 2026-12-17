
Loading older messages…
Task P01-T005 completed. Data cleaning and preprocessing successful. Assessment score: 10/10. Start Session 6: Exploratory Data Analysis and Feature Engineering.
Mission 2027 | Meeting 004
PROJECT P01 · 11 DECEMBER 2026
ChurnIQ — Customer Churn Prediction
Project task completion
5/9 tasks

Environment and project setup
Completed
Git and GitHub fundamentals
Completed
Machine learning fundamentals
Completed
Dataset exploration
Completed
Data cleaning and preprocessing
Completed
EDA and feature engineering
In progress
Model development
Pending
Model evaluation
Pending
Streamlit application and deployment
Pending
ML fundamentals
8/10
Dataset exploration
8/10
Preprocessing
10/10
Good afternoon, colleague. Congratulations on achieving 10/10 in the preprocessing assessment. You also gained practical debugging experience by identifying the encoding error, investigating missing values and correcting validation logic.

We are approaching our December 13 deadline. We have four major tasks remaining, so we will focus on completing a functional, well-tested project before adding advanced features.

Session 6: Exploratory Data Analysis and Feature Engineering
Parameter

Details

Task ID

P01-T006

Estimated duration

120–150 minutes

Difficulty

Intermediate

Primary libraries

Pandas, NumPy, Matplotlib, Seaborn

Deliverable

EDA and feature engineering notebook

In this session, I will explain the thinking behind every important code cell, especially how to select the correct functions and generate code independently.

Part A — Exploratory Data Analysis (EDA)
1. What is EDA?
Exploratory Data Analysis is the process of examining, summarising and visualising data to understand its characteristics, relationships, patterns and anomalies.

In our project, we don't simply want to predict whether a customer will leave. We also want to understand which characteristics are associated with customers leaving.

For example:

Are newly registered customers more likely to leave?

Are customers paying higher monthly charges more likely to churn?

Does contract duration influence churn patterns?

Is technical support associated with customer retention?

Which features may be useful for prediction?

2. Types of EDA
Univariate


Analysis of one variable.
Example: Tenure distribution.

Bivariate


Analysis of two variables.
Example: Contract vs Churn.

Multivariate


Analysis of multiple variables.
Example: Correlation matrix.

Analysis type

Common techniques

Univariate

Histogram, count plot, box plot

Bivariate

Scatter plot, grouped bar chart, cross-tabulation

Multivariate

Heatmap, pair plot, grouped analysis

3. Create the EDA notebook
Create a new notebook inside the notebooks folder.

 notebooks/

01_ml_fundamentals.ipynb

02_data_exploration.ipynb

03_data_preprocessing.ipynb

04_eda_feature_engineering.ipynb

New
Cell 1 — Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

We have used these libraries before, but today we will explore their visualisation capabilities in more detail.

Library

Responsibility

Pandas

Data manipulation and analysis

NumPy

Numerical operations

Matplotlib

Creating and customising graphs

Seaborn

Statistical visualisation

Cell 2 — Load the cleaned dataset
data = pd.read_csv("../data/customer_churn_cleaned.csv")

data.head()

Use the actual filename that you saved during Session 5.

Cell 3 — Recreate the training partition
To avoid using our final testing dataset to make feature engineering decisions, we will conduct detailed EDA on the training partition.

from sklearn.model_selection import train_test_split

X = data.drop(columns=["Churn"])
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

Use the same splitting parameters and original row order as Session 5.

Cell 4 — Prepare the EDA dataframe
eda = X_train.copy()

eda["Churn"] = y_train

eda.head()

Why are we doing this?
We separated the features and target during preprocessing. However, for EDA, we need to analyse their relationships together.

We are creating a separate dataframe called eda that contains both training features and training labels.

The testing dataset remains untouched.

Cell 5 — Set the visualisation style
sns.set_theme(style="whitegrid")

This changes the appearance of Seaborn graphs and adds grid lines to make them easier to interpret.

4. Univariate analysis
4.1 Histogram — Customer tenure distribution
A histogram represents the frequency distribution of numerical data.

Cell 6
plt.figure(figsize=(8, 5))

sns.histplot(
    data=eda,
    x="tenure",
    bins=20,
    kde=True
)

plt.title("Customer Tenure Distribution")
plt.xlabel("Tenure in Months")
plt.ylabel("Number of Customers")
plt.show()

Understand each line
Code

Meaning

plt.figure()

Creates a plotting area

figsize=(8,5)

Width and height in inches

sns.histplot()

Creates a histogram

data=eda

Specifies the dataframe

x="tenure"

Selects the numerical variable

bins=20

Divides values into 20 intervals

kde=True

Adds a smooth density curve

plt.title()

Adds the graph title

plt.show()

Displays the graph

Customer tenure distribution

Illustrative distribution, not an executed result from your notebook.
How to interpret it
Look for:

Intervals containing the most customers.

Whether the distribution is symmetric or skewed.

Whether customers are concentrated near short or long tenure periods.

What is KDE?
KDE stands for Kernel Density Estimation. It provides a smooth estimate of the distribution instead of representing frequencies using only bars.

4.2 Histogram — Monthly charges
Cell 7
plt.figure(figsize=(8, 5))

sns.histplot(
    data=eda,
    x="MonthlyCharges",
    bins=20,
    kde=True
)

plt.title("Monthly Charges Distribution")
plt.show()

Notice that we have reused the same logic.

Only the column name and title have changed.

Programming lesson: Once you understand a function, you can reuse it for multiple attributes instead of learning new code for every question.

4.3 Box plot — Detect potential outliers
A box plot summarises numerical data using quartiles, the median and whiskers. It also identifies potential outliers.


You have already studied quartiles and measures of dispersion in Business Statistics. We are now applying them to real data analysis.

Cell 8
plt.figure(figsize=(8, 4))

sns.boxplot(
    data=eda,
    x="MonthlyCharges"
)

plt.title("Monthly Charges Box Plot")
plt.show()

How are outliers identified?
I
Q
R
=
Q
3
−
Q
1
IQR=Q 
3
​
 −Q 
1
​
 
Lower bound
=
Q
1
−
1.5
(
I
Q
R
)
Lower bound=Q 
1
​
 −1.5(IQR)
Upper bound
=
Q
3
+
1.5
(
I
Q
R
)
Upper bound=Q 
3
​
 +1.5(IQR)
Values outside these bounds are considered potential outliers.

Cell 9 — Calculate outliers manually
Q1 = eda["MonthlyCharges"].quantile(0.25)

Q3 = eda["MonthlyCharges"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR

upper = Q3 + 1.5 * IQR

print("Lower bound:", lower)
print("Upper bound:", upper)

Cell 10 — Find outlier records
outliers = eda[
    (eda["MonthlyCharges"] < lower) |
    (eda["MonthlyCharges"] > upper)
]

print("Number of outliers:", len(outliers))

Here, | represents the OR operation.

A record is selected if its value is below the lower bound or above the upper bound.

Should we remove all outliers?
No. A customer paying a very high bill may be a genuine customer with premium services.

Outliers are not automatically errors. We must investigate their business meaning before removing them.

4.4 Count plot — Contract distribution
A count plot displays the number of observations in each category.

Cell 11
plt.figure(figsize=(8, 5))

sns.countplot(
    data=eda,
    x="Contract"
)

plt.title("Customer Contract Distribution")
plt.show()

Histogram vs count plot
Histogram

Count plot

Numerical data

Categorical data

Uses intervals or bins

Uses categories

Example: MonthlyCharges

Example: Contract

5. Bivariate analysis
This is where our analysis becomes directly relevant to customer churn.

5.1 Contract type vs Churn
Cell 12
plt.figure(figsize=(8, 5))

sns.countplot(
    data=eda,
    x="Contract",
    hue="Churn"
)

plt.title("Contract Type vs Customer Churn")
plt.show()

What is hue?
The hue parameter divides each category into additional groups using different colours.

Effect of adding hue

Use hue="Churn"

0 — Retained
1 — Churned
Reference counts from the full standard dataset, used here to demonstrate hue.
Without hue, we see the total number of customers in each contract category.

With hue, we can distinguish churned and retained customers within each category.

5.2 Calculate contract-wise churn rate
Remember Question 9 from our previous independent assignment?

We calculated churn percentage using groupby() and conditional filtering.

Today, I will introduce a shorter method.

Cell 13
contract_churn = eda.groupby("Contract")["Churn"].mean() * 100

print(contract_churn)

Why does mean() calculate churn rate?
Because our target contains only zeros and ones.

Consider this example:

Customer

Churn

C001

1

C002

0

C003

1

C004

0

C005

0

The mean is:

1
+
0
+
1
+
0
+
0
5
=
0.4
5
1+0+1+0+0
​
 =0.4
Multiplying by 100:

0.4
×
100
=
40
%
0.4×100=40%
Therefore, the mean of a binary target represents the proportion of positive cases.

This is a very useful data analysis technique.

Cell 14 — Visualise churn percentages
contract_churn.plot(
    kind="bar",
    color="steelblue"
)

plt.title("Churn Rate by Contract Type")
plt.ylabel("Churn Percentage")
plt.xlabel("Contract")
plt.xticks(rotation=0)
plt.show()

Churn rate by contract
Month-to-month
42.71%

One year
11.27%

Two year
2.83%

Full-dataset reference percentages. Your training-only results will differ slightly.
Business insight
Customers with month-to-month contracts have substantially higher observed churn rates than customers with long-term contracts.

This makes Contract a promising predictive feature, although the relationship does not establish causation.

5.3 Tenure vs Churn
We want to understand whether customers who leave generally have shorter tenure.

Cell 15
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=eda,
    x="Churn",
    y="tenure"
)

plt.title("Customer Tenure vs Churn")
plt.show()

Tenure comparison

Illustrative box plots showing the typical tenure difference.
Cell 16 — Verify the visual finding numerically
eda.groupby("Churn")["tenure"].mean()

How did we generate this code?

Requirement

Code

Select dataframe

eda

Divide customers by churn

.groupby("Churn")

Select tenure

["tenure"]

Calculate average

.mean()

This is the exact thinking process you should follow when writing Pandas code independently.

5.4 MonthlyCharges vs Churn
Cell 17
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=eda,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.show()

Cell 18
eda.groupby("Churn")["MonthlyCharges"].mean()

Compare the average monthly charges of retained and churned customers.

If churned customers pay more on average, we can record that as an observed association. We cannot automatically conclude that higher prices caused them to leave.

5.5 InternetService vs Churn
Cell 19
Because you manually encoded InternetService during Session 5, we will temporarily restore readable category names for visualisation.

eda["InternetServiceName"] = eda["InternetService"].map({
    0: "Fiber optic",
    1: "DSL",
    2: "No"
})

This matches your previously chosen encoding.

If your cleaned CSV already contains the original text categories, use the following instead:

eda["InternetServiceName"] = eda["InternetService"]

Use only the appropriate version.

Cell 20
internet_churn = eda.groupby(
    "InternetServiceName"
)["Churn"].mean() * 100

print(internet_churn)

Cell 21
internet_churn.plot(kind="bar")

plt.title("Churn Rate by Internet Service")
plt.ylabel("Churn Percentage")
plt.xticks(rotation=0)
plt.show()

Internet service and churn
Fiber optic
41.89%

DSL
18.96%

No internet
7.40%

Reference rates from the full standard dataset.
This also demonstrates why preserving the distinction between DSL and Fiber optic is important for our model.

6. Multivariate analysis
6.1 Correlation analysis
Correlation measures the strength and direction of a linear relationship between two numerical variables.

The Pearson correlation coefficient ranges from -1 to +1.


+1
Positive

0
No linear correlation

−1
Negative
You studied correlation during Business Statistics. Pandas allows us to calculate the correlation matrix without manually applying the mathematical formula.

Cell 22 — Select numerical attributes
numerical_data = eda[
    ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
]

numerical_data.head()

We are deliberately selecting meaningful numerical measurements and the binary target.

We are not including arbitrary integer codes such as InternetService because Pearson correlation on those codes could produce misleading interpretations.

Cell 23 — Calculate correlation
correlation = numerical_data.corr()

print(correlation)

The corr() function calculates Pearson correlation by default.

Cell 24 — Create a heatmap
plt.figure(figsize=(8, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Correlation Heatmap")
plt.show()

Correlation heatmap

Illustrative approximate correlations for the standard dataset.
Understand the parameters
Parameter

Purpose

annot=True

Displays correlation values inside cells

cmap="coolwarm"

Uses contrasting colours for relationships

fmt=".2f"

Displays two decimal places

vmin=-1

Minimum colour scale

vmax=1

Maximum colour scale

Interpretation
Tenure and TotalCharges are typically strongly positively correlated. This is understandable because customers who stay longer generally accumulate higher total charges.

Tenure is negatively correlated with churn, meaning customers with longer tenure tend to have lower observed churn.

However, a low Pearson correlation does not necessarily mean a feature is useless. It may have nonlinear relationships or interactions with other features.

6.2 Scatter plot — Tenure, TotalCharges and Churn
Cell 25
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=eda,
    x="tenure",
    y="TotalCharges",
    hue="Churn",
    alpha=0.5
)

plt.title("Tenure and Total Charges by Churn")
plt.show()


Retained
Churned
Simulated points demonstrating the expected relationship, not actual customer records.
Here we are analysing three variables simultaneously:

X-axis: tenure.

Y-axis: TotalCharges.

Colour: Churn.

The alpha=0.5 parameter makes points partially transparent, helping us see overlapping observations.

Part B — Feature Engineering
7. What is feature engineering?
Feature engineering is the process of creating or transforming input features using existing data to help a machine learning model capture useful patterns.

It is different from feature selection.

Feature engineering

Feature selection

Creates or transforms features

Chooses useful existing features

Can increase feature count

Often reduces feature count

Example: TotalServices

Example: Removing customerID

Consider a customer with the following attributes:

Tenure
24 months
Total charges
2,400
Monthly charges
120
Services subscribed
5
Engineered features
Average historical charge
100
Current vs historical charge
20
These new features may provide additional useful representations of existing information.

For ChurnIQ, we will investigate four engineered features.

8. Feature 1 — TenureGroup
Instead of representing tenure only as a numerical value, we can also represent the customer's lifecycle stage.

Tenure

Customer group

0–12 months

New

13–24 months

Developing

25–48 months

Established

49–72 months

Long-term

These boundaries are initial business-oriented choices, not proven optimal thresholds.

Cell 26
eda["TenureGroup"] = pd.cut(
    eda["tenure"],
    bins=[-1, 12, 24, 48, np.inf],
    labels=[
        "New",
        "Developing",
        "Established",
        "Long-term"
    ]
)

What is pd.cut()?
The cut() function converts continuous numerical values into categories based on specified intervals.

Interactive tenure grouping
Customer tenure
18 months
New

Developing

Established

Long-term

Assigned category
Developing
Understand the parameters
bins=[-1,12,24,48,np.inf] creates four intervals. We start from -1 so that zero tenure is included, and use infinity as the final boundary to support future customers with tenure beyond 72 months.

labels assigns a meaningful name to each interval.

Cell 27 — Verify
eda[["tenure", "TenureGroup"]].head(10)

Cell 28 — Analyse the new feature
eda.groupby(
    "TenureGroup",
    observed=True
)["Churn"].mean() * 100

The observed=True parameter includes only categories that are actually present in the dataframe.

9. Feature 2 — TotalServices
We have multiple service-related columns in our dataset.

Instead of examining every service separately, we can also count how many selected services a customer uses.

Consider this example:

Customer service profile

PhoneService

OnlineSecurity

OnlineBackup

DeviceProtection

TechSupport

StreamingTV

StreamingMovies
Engineered feature
TotalServices

4
Cell 29 — Define the service columns
service_columns = [
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

This list defines our specific service-count feature. It does not include every possible telecom service.

Cell 30 — Check the original values
eda[service_columns].head()

If the columns still contain Yes and No categories, use the following code.

Cell 31 — Calculate TotalServices
eda["TotalServices"] = (
    eda[service_columns] == "Yes"
).sum(axis=1)

Understand this code step by step
First:

eda[service_columns]

Selects the seven columns.

Next:

eda[service_columns] == "Yes"

Converts the selected values into Boolean values.

PhoneService

OnlineSecurity

TechSupport

True

False

True

True

True

True

False

False

True

Finally:

.sum(axis=1)

Counts the number of True values across each row.

Customer

Total services in example

Customer 1

2

Customer 2

3

Customer 3

1

If you manually encoded any service columns, inspect their mappings first. Do not compare encoded numerical values with "Yes" because that would incorrectly count them as false.

Understanding axis
axis=0


Sum down each column.
axis=1


Sum across each row.
Cell 32 — Verify the new feature
eda[service_columns + ["TotalServices"]].head()

Cell 33 — Analyse service count and churn
eda.groupby("TotalServices")["Churn"].mean() * 100

Investigate whether customers using more services have higher or lower observed churn rates.

10. Feature 3 — AverageMonthlyCharge
We already have:

TotalCharges: accumulated charges.

tenure: number of months.

MonthlyCharges: current monthly charges.

We can estimate the average accumulated charge per month.

AverageMonthlyCharge
=
TotalCharges
tenure
AverageMonthlyCharge= 
tenure
TotalCharges
​
 
Problem: Division by zero
Some customers have zero tenure.

Dividing by zero can produce undefined or infinite values, so we need to handle those records carefully.

Cell 34
eda["AverageMonthlyCharge"] = (
    eda["TotalCharges"] /
    eda["tenure"].replace(0, np.nan)
)

Cell 35
eda["AverageMonthlyCharge"] = (
    eda["AverageMonthlyCharge"].fillna(
        eda["MonthlyCharges"]
    )
)

Explanation
First, we temporarily replace zero tenure with NaN in the denominator.

Then we calculate the average charges.

For customers without historical tenure, we use their current monthly charge as a fallback estimate.

Tenure

TotalCharges

MonthlyCharges

Engineered average

12

1200

110

100

24

2400

120

100

0

0

80

80

This fallback is an engineering assumption, not a measured historical average.

Cell 36 — Verify
eda[
    [
        "tenure",
        "TotalCharges",
        "MonthlyCharges",
        "AverageMonthlyCharge"
    ]
].head(10)

11. Feature 4 — ChargeDifference
We can compare the current monthly charge with the customer's estimated historical monthly charge.

ChargeDifference
=
MonthlyCharges
−
AverageMonthlyCharge
ChargeDifference=MonthlyCharges−AverageMonthlyCharge
Cell 37
eda["ChargeDifference"] = (
    eda["MonthlyCharges"] -
    eda["AverageMonthlyCharge"]
)

Charge difference calculator
Current monthly charge
100

Historical monthly average
75

ChargeDifference
+25
Current charge is higher than the estimated historical average.

A positive difference may be associated with churn, but it does not necessarily prove that the provider recently increased the customer's price.

Cell 38 — Investigate the relationship
eda.groupby("Churn")["ChargeDifference"].mean()

12. Validate engineered features
Whenever we create new features, we must check whether they introduce data quality problems.

Cell 39
new_features = [
    "TenureGroup",
    "TotalServices",
    "AverageMonthlyCharge",
    "ChargeDifference"
]

print(eda[new_features].isnull().sum())

Expected output:

TenureGroup             0
TotalServices           0
AverageMonthlyCharge    0
ChargeDifference        0
Cell 40
print(eda[new_features].describe(include="all"))

Cell 41 — Assertions
assert eda[new_features].isnull().sum().sum() == 0, "Missing values found"

assert eda["TotalServices"].between(0, 7).all(), "Invalid service count"

assert np.isfinite(
    eda[["AverageMonthlyCharge", "ChargeDifference"]]
).all().all(), "Invalid numerical values"

assert len(eda) == len(X_train), "Row count changed"

print("Feature engineering validation passed.")

New functions introduced
Function

Purpose

between(0,7)

Checks whether values lie within a range

all()

Checks whether every condition is true

np.isfinite()

Detects infinite and invalid numerical values

13. Make feature engineering reusable
Until now, we have written feature engineering operations individually inside the notebook.

However, our future Streamlit application will receive new customer information. We need to apply exactly the same transformations to those customers.

Therefore, we should create a reusable Python function.

Cell 42
def create_features(df):

    df = df.copy()

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=[
            "New",
            "Developing",
            "Established",
            "Long-term"
        ]
    )

    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    df["AverageMonthlyCharge"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, np.nan)
    ).fillna(df["MonthlyCharges"])

    df["ChargeDifference"] = (
        df["MonthlyCharges"] -

Understand the function
Code

Purpose

def create_features(df)

Defines a reusable function

df.copy()

Protects the original dataframe

Feature creation statements

Generate four new attributes

return df

Returns the modified dataframe

This function assumes that the selected service columns retain their original Yes/No-style categories.

Cell 43 — Test the function
X_train_engineered = create_features(X_train)

print("Before:", X_train.shape)
print("After:", X_train_engineered.shape)

Expected output:

Before: (5634, 19)
After:  (5634, 23)
19
Original features
4
Engineered features
23
Total features
We will compare models with and without these engineered features during model development. Adding more features does not guarantee better predictions.

Important engineering decision
We will need to update our ColumnTransformer in Session 7.

New feature

Transformation

TenureGroup

OneHotEncoder

TotalServices

StandardScaler

AverageMonthlyCharge

StandardScaler

ChargeDifference

StandardScaler

Do not reuse the old fitted preprocessor directly on the expanded feature set.

14. Document business insights
Create a Markdown cell in your notebook and record your actual observations.

You can use this structure:

Exploratory Data Analysis — ChurnIQ
Objective
To investigate customer characteristics associated with churn and identify potentially useful predictive features.

Key Findings
Contract type and customer churn:

Customer tenure and churn:

Monthly charges and churn:

Internet service and churn:

Correlation between numerical features:

Feature Engineering
The following features were investigated:

TenureGroup

TotalServices

AverageMonthlyCharge

ChargeDifference

Data Quality
Engineered features were checked for missing values, invalid numerical values and unexpected changes in record count.

Conclusion
The observed relationships will be used to guide model development. The usefulness of engineered features will be evaluated through training-set cross-validation. Observed associations do not establish causation.

Fill the findings using your actual notebook results rather than copying assumed conclusions.

15. Independent coding assignment
Considering your difficulty in the previous assignment, I have arranged these questions in increasing difficulty and provided guidance on how to generate the code.

Independent EDA coding practice
Attempt the code yourself before revealing the solution.
Easy
1. Create a histogram for TotalCharges.

Write your Python code...

Easy
2. Create a count plot for PaymentMethod with Churn as hue.

Write your Python code...

Intermediate
3. Calculate churn percentage for each TechSupport category.

Write your Python code...

Intermediate
4. Find the PaymentMethod with the highest churn rate.

Write your Python code...

Intermediate
5. Count customers who have subscribed to at least five selected services.

Write your Python code...

Challenge
6. Create a new binary feature called IsNewCustomer for tenure of six months or less.

Write your Python code...

Challenge
7. Compare the average TotalServices of churned and retained customers.

Write your Python code...

16. Update GitHub
Save the notebook and update the project README with the EDA findings.

Execute these commands from the project root.

git status

git add notebooks/04_eda_feature_engineering.ipynb README.md

git commit -m "Implement exploratory data analysis and feature engineering"

git push

17. Technical assessment
Passing target: 8/10

EDA and feature engineering assessment
10 marks
1. What is the primary purpose of EDA?


Deploy the application

Understand data patterns and relationships

Automatically train a model
2. Which graph is suitable for numerical frequency distributions?


Histogram

Count plot

Pie chart
3. What does hue do in Seaborn?


Deletes missing values

Changes the dataset size

Groups observations using different colours
4. What is the formula for IQR?


Q1 + Q3

Q3 - Q1

Q3 / Q1
5. What does the mean of a binary 0/1 target represent?


Proportion of positive cases

Number of features

Standard deviation
6. What does a correlation of -0.9 indicate?


No linear relationship

Strong positive linear relationship

Strong negative linear relationship
7. What is feature engineering?


Deleting all numerical features

Creating or transforming useful input features

Increasing the number of customers
8. What does sum(axis=1) calculate?


Sum across each row

Sum down each column

Sum of all column names
9. Should all potential outliers be removed?


Yes, always

Only when their values are positive

No, investigate their meaning first
10. Does adding engineered features always improve model performance?


Yes

No, improvement must be evaluated

Only if there are exactly four new features
18. Task P01-T006 — Completion checklist
EDA and feature engineering
0/17
0%

Created EDA notebook

Loaded cleaned dataset

Recreated training partition

Completed univariate analysis

Understood histograms and count plots

Investigated potential outliers

Completed bivariate analysis

Calculated category-wise churn rates

Created correlation heatmap

Understood multivariate analysis

Created four engineered features

Passed feature engineering validation

Created reusable feature engineering function

Documented actual business findings

Completed independent coding assignment

Committed and pushed notebook to GitHub

Scored at least 8/10 in assessment
Meeting closure and next session
Our next session is the most important milestone of ChurnIQ: Machine Learning Model Development.

We will cover Logistic Regression, Decision Tree, Random Forest, baseline classifiers, model pipelines, cross-validation, hyperparameters and model comparison.

For this session, I have selected four initial engineered features and their definitions. Their predictive usefulness is not yet established. We will evaluate them rather than automatically accepting them into the final model.

I have also assumed that your cleaned CSV retains the original row order and that the service columns, apart from your InternetService mapping, still contain their original categories. I have not executed your local notebook; the graphs above are illustrative or reference values, and your actual training results must be verified.

By the end of Session 7, we should have our first trained customer churn prediction model.

Please also allow me to see rest of the session here i want load them offline because in our region govt annouce internet closure!
Yes. Since an internet shutdown has been announced in your region, you should have all the remaining ChurnIQ sessions available before losing connectivity.

You are currently working on Session 6, Part B — Feature Engineering. I will provide the remaining three sessions together so that you can continue independently.

Session	Task ID	Topic	Estimated time
7	P01-T007	Machine Learning Model Development	3 hours
8	P01-T008	Model Evaluation and Hyperparameter Tuning	2–3 hours
9	P01-T009	Streamlit Application and Project Completion	3 hours
You can complete the remaining project in approximately 8–10 working hours.

Important: Copy this response into a local text file or your Documentation.txt file. Do not depend on the ChatGPT app remaining accessible offline.

Before the internet shutdown
Activate your virtual environment and ensure all required libraries are installed.

.\venv\Scripts\Activate.ps1
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib jupyter
Verify the installation:

pip list
Save the dependencies:

pip freeze > requirements.txt
You can perform model training, evaluation, Streamlit development and local Git commits without internet access. GitHub pushing and online deployment will require connectivity.

Session 7 — Machine Learning Model Development
Task ID: P01-T007

Objective: Train and compare multiple classification models for customer churn prediction.

Create the notebook:

notebooks/05_model_development.ipynb
1. Understand the algorithms
We will train four models.

Algorithm	Purpose
Dummy Classifier	Baseline performance
Logistic Regression	Predict churn probability using a statistical model
Decision Tree	Predict using decision rules
Random Forest	Combine multiple decision trees
Logistic Regression
Despite its name, Logistic Regression is a classification algorithm.

It uses the sigmoid function to convert a numerical score into a probability between 0 and 1.

P
=
1
1
+
e
−
z
P= 
1+e 
−z
 
1
​
 
Where:

z
=
b
0
+
b
1
x
1
+
b
2
x
2
+
⋯
+
b
n
x
n
z=b 
0
​
 +b 
1
​
 x 
1
​
 +b 
2
​
 x 
2
​
 +⋯+b 
n
​
 x 
n
​
 
For example, if a customer's predicted churn probability is 0.78, the model predicts churn when using a threshold of 0.5.

Decision Tree
A Decision Tree divides customers into groups based on learned conditions.

For example, an illustrative decision rule might be:

Contract = Month-to-month?
    |
    |-- Yes
    |     |
    |     |-- Tenure <= 12?
    |           |-- Yes: Churn
    |           |-- No: Retained
    |
    |-- No: Retained
The actual rules are learned from training data.

Random Forest
Random Forest trains multiple decision trees using randomised training samples and feature selection. Their predictions are combined to produce a final prediction.

It generally reduces the instability and overfitting associated with individual decision trees.

Cell 1 — Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
Cell 2 — Load cleaned data
data = pd.read_csv("../data/customer_churn_cleaned.csv")

data.head()
Use your actual CSV filename.

Cell 3 — Separate features and target
X = data.drop(columns=["Churn"])
y = data["Churn"]

print(X.shape)
print(y.shape)
Expected shapes:

(7043, 19)
(7043,)
Cell 4 — Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
We are maintaining the same training and testing partitions used in earlier sessions.

Cell 5 — Create a reusable feature engineering module
Inside your src folder, create:

src/feature_engineering.py
Write the following code inside it:

import pandas as pd
import numpy as np


def create_features(df):

    df = df.copy()

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=[
            "New",
            "Developing",
            "Established",
            "Long-term"
        ]
    )

    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    df["AverageMonthlyCharge"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, np.nan)
    ).fillna(df["MonthlyCharges"])

    df["ChargeDifference"] = (
        df["MonthlyCharges"] -
        df["AverageMonthlyCharge"]
    )

    return df
This is the same function from Session 6, but now it is stored in a separate Python file so that our notebooks and Streamlit application can reuse it.

This function assumes the seven service columns still contain their original text categories.

Cell 6 — Import the feature engineering function
Return to your notebook.

import sys

sys.path.insert(0, "..")

from src.feature_engineering import create_features
sys.path tells Python where to search for imported modules.

Cell 7 — Generate engineered features
X_train_engineered = create_features(X_train)

print(X_train_engineered.shape)

X_train_engineered.head()
Expected shape:

(5634, 23)
Cell 8 — Define numerical and categorical features
numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "TotalServices",
    "AverageMonthlyCharge",
    "ChargeDifference"
]

categorical_features = [
    col for col in X_train_engineered.columns
    if col not in numerical_features
]
Cell 9 — Create the preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)
You already understand this from Session 5.

2. Understanding Machine Learning Pipelines
A pipeline combines preprocessing and model training into one object.

Raw customer data
        |
        v
Feature Engineering
        |
        v
Scaling + One-Hot Encoding
        |
        v
Classification Model
        |
        v
Churn Prediction
Why use pipelines?
Pipelines ensure that preprocessing is performed consistently during training, validation and prediction. They also prevent preprocessing from learning information from validation data during cross-validation.

Cell 10 — Import FunctionTransformer
from sklearn.preprocessing import FunctionTransformer
FunctionTransformer allows us to include our custom Python function inside a Scikit-learn pipeline.

Cell 11 — Create the Logistic Regression pipeline
logistic_pipeline = Pipeline([
    (
        "features",
        FunctionTransformer(
            create_features,
            validate=False
        )
    ),
    ("preprocessor", preprocessor),
    (
        "model",
        LogisticRegression(max_iter=1000)
    )
])
Understand the parameters
Parameter	Meaning
features	Creates engineered features
preprocessor	Scales and encodes features
model	Performs classification
max_iter=1000	Maximum optimisation iterations
validate=False	Allows our function to receive a dataframe
Cell 12 — Train the first model
logistic_pipeline.fit(X_train, y_train)

print("Logistic Regression trained successfully")
The .fit() function now performs feature engineering, preprocessing and model training automatically.

Cell 13 — Make a sample prediction
Use training records for this demonstration, keeping the final test set untouched.

predictions = logistic_pipeline.predict(
    X_train.head(5)
)

print(predictions)
Possible output:

[0 1 0 0 1]
Here, 0 means retained and 1 means churned.

Cell 14 — Predict probabilities
probabilities = logistic_pipeline.predict_proba(
    X_train.head(5)
)

print(probabilities)
Illustrative output:

[[0.85 0.15]
 [0.20 0.80]
 [0.72 0.28]
 [0.90 0.10]
 [0.35 0.65]]
The first column represents the probability of retention. The second represents the probability of churn.

To extract only churn probabilities:

print(probabilities[:, 1])
The colon selects all rows, while 1 selects the second column.

Cell 15 — Define all models
models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}
Important parameters
Parameter	Meaning
n_estimators=100	Random Forest contains 100 trees
random_state=42	Reproducible random operations
most_frequent	Predicts the most common target class
The Dummy Classifier helps us determine whether our machine learning models actually provide value beyond a simple majority-class prediction.

3. Cross-validation
Instead of judging models using a single validation partition, we divide the training dataset into five folds.

Iteration	Fold 1	Fold 2	Fold 3	Fold 4	Fold 5
1	Validate	Train	Train	Train	Train
2	Train	Validate	Train	Train	Train
3	Train	Train	Validate	Train	Train
4	Train	Train	Train	Validate	Train
5	Train	Train	Train	Train	Validate
The average validation performance provides a more reliable estimate than one validation split.

Cell 16 — Create stratified cross-validation
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
StratifiedKFold maintains approximately equal class proportions across the folds.

Cell 17 — Define evaluation metrics
scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]
We will explain these metrics thoroughly in Session 8.

Cell 18 — Compare all models
from sklearn.base import clone

results = []

for name, model in models.items():

    pipeline = Pipeline([
        (
            "features",
            FunctionTransformer(
                create_features,
                validate=False
            )
        ),
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    results.append({
        "Model": name,
        "Accuracy": scores["test_accuracy"].mean(),
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1": scores["test_f1"].mean(),
        "ROC_AUC": scores["test_roc_auc"].mean()
    })
Understand this important cell
results = [] creates an empty list for storing results.

models.items() provides each model's name and object.

The for loop trains and evaluates each model individually.

clone(preprocessor) creates a fresh, unfitted preprocessor.

cross_validate() evaluates the complete pipeline across five folds.

scores["test_accuracy"].mean() calculates average validation accuracy. Despite the word test in this key, it refers to cross-validation folds, not our final held-out test dataset.

results.append() stores the calculated metrics inside the list.

The Dummy Classifier may generate an undefined precision warning because it predicts no churned customers. This is expected for that baseline.

Cell 19 — Display the comparison
results_df = pd.DataFrame(results)

results_df.round(4)
Illustrative performance ranges:

Model	Accuracy	ROC-AUC
Dummy Classifier	73–74%	0.50
Logistic Regression	79–82%	0.82–0.86
Decision Tree	71–76%	0.65–0.73
Random Forest	77–81%	0.80–0.85
These are reference ranges, not guaranteed results.

Cell 20 — Visualise model performance
plt.figure(figsize=(10, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="ROC_AUC"
)

plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.title("Model Comparison")
plt.show()
Cell 21 — Identify the highest-scoring model
best_index = results_df["ROC_AUC"].idxmax()

print(results_df.loc[best_index])
idxmax() returns the index of the highest value.

.loc[] retrieves the corresponding row.

Cell 22 — Compare with original features
We should verify whether our four engineered features actually improve model performance.

original_numerical = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

original_categorical = [
    col for col in X_train.columns
    if col not in original_numerical
]
original_preprocessor = ColumnTransformer([
    (
        "num",
        StandardScaler(),
        original_numerical
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        original_categorical
    )
])
original_pipeline = Pipeline([
    ("preprocessor", original_preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])
from sklearn.model_selection import cross_val_score

original_scores = cross_val_score(
    original_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

engineered_scores = cross_val_score(
    logistic_pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc"
)

print("Original:", original_scores.mean())
print("Engineered:", engineered_scores.mean())
If engineered features do not improve validation performance, retaining the simpler model is a reasonable choice.

Session 7 independent assignment
Question	Hint
Find the model with highest recall	idxmax()
Find the model with highest F1 score	idxmax()
Sort models by ROC-AUC	sort_values()
Calculate improvement over baseline accuracy	Subtraction
Train a Random Forest with 200 trees	n_estimators=200
Session 7 assessment
What is the purpose of a Dummy Classifier?
Why is Logistic Regression a classification algorithm?
What does predict_proba() return?
What does n_estimators mean?
What is cross-validation?
Why do we use pipelines?
Why should preprocessing be fitted separately inside each fold?
What does idxmax() return?
Does adding features always improve performance?
Why should the final test set remain untouched?
Session 7 Git commit
git add notebooks/05_model_development.ipynb src/feature_engineering.py
git commit -m "Train and compare customer churn classification models"
Session 8 — Model Evaluation and Hyperparameter Tuning
Task ID: P01-T008

Objective: Select, optimise, evaluate and save the final machine learning model.

Create:

notebooks/06_model_evaluation.ipynb
You can copy Cells 1–11 and Cell 16 from Session 7 into this notebook to recreate the required variables.

1. Confusion Matrix
Suppose our model predicts churn for 100 customers.

Actual / Predicted	Retained (0)	Churned (1)
Retained (0)	60 (TN)	10 (FP)
Churned (1)	8 (FN)	22 (TP)
Term	Meaning
True Positive	Correctly predicted churn
True Negative	Correctly predicted retention
False Positive	Predicted churn, but customer stayed
False Negative	Predicted retention, but customer left
For a telecom company, false negatives can be particularly important because the company misses opportunities to retain at-risk customers.

2. Evaluation metrics
Accuracy
Overall proportion of correct predictions.

A
c
c
u
r
a
c
y
=
T
P
+
T
N
T
P
+
T
N
+
F
P
+
F
N
Accuracy= 
TP+TN+FP+FN
TP+TN
​
 
Precision
Out of all customers predicted to churn, how many actually churned?

P
r
e
c
i
s
i
o
n
=
T
P
T
P
+
F
P
Precision= 
TP+FP
TP
​
 
Recall
Out of all customers who actually churned, how many did the model identify?

R
e
c
a
l
l
=
T
P
T
P
+
F
N
Recall= 
TP+FN
TP
​
 
F1 Score
Balances precision and recall.

F
1
=
2
×
P
r
e
c
i
s
i
o
n
×
R
e
c
a
l
l
P
r
e
c
i
s
i
o
n
+
R
e
c
a
l
l
F1=2× 
Precision+Recall
Precision×Recall
​
 
ROC-AUC
Measures the model's ability to rank positive cases above negative cases across different classification thresholds.

ROC-AUC	General interpretation
0.50	Random discrimination
0.70	Moderate discrimination
0.80	Good discrimination
0.90	Strong discrimination
1.00	Perfect discrimination
These interpretations are general guidelines, not universal performance standards.

3. Hyperparameter tuning
Parameters are learned by the model during training. Hyperparameters are settings chosen before training.

Model parameters	Hyperparameters
Logistic Regression coefficients	C
Logistic Regression intercept	max_iter
Learned tree split conditions	max_depth
Learned tree structure	min_samples_split
Cell 1 — Import tuning and evaluation libraries
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)
Cell 2 — Define Logistic Regression hyperparameters
logistic_params = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}
What is C?
C controls the inverse strength of regularisation.

C value	Regularisation
Small	Stronger
Large	Weaker
Regularisation helps control model complexity.

class_weight="balanced" gives greater importance to the minority class during training.

Cell 3 — Create GridSearchCV
logistic_grid = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_params,
    cv=cv,
    scoring="roc_auc",
    n_jobs=1
)
GridSearchCV evaluates every specified combination of hyperparameters.

Here we have five C values and two class-weight options.

5
×
2
×
5
=
50
5×2×5=50
That means 50 cross-validation model fits, plus a final refit.

Cell 4 — Perform tuning
logistic_grid.fit(X_train, y_train)
Cell 5 — Display the best parameters
print("Best parameters:")

print(logistic_grid.best_params_)

print("Best ROC-AUC:")

print(logistic_grid.best_score_)
Cell 6 — Create Random Forest pipeline
random_forest_pipeline = Pipeline([
    (
        "features",
        FunctionTransformer(
            create_features,
            validate=False
        )
    ),
    ("preprocessor", clone(preprocessor)),
    (
        "model",
        RandomForestClassifier(
            random_state=42
        )
    )
])
Ensure you have imported:

from sklearn.base import clone
Cell 7 — Define Random Forest hyperparameters
rf_params = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, 10, None],
    "model__min_samples_split": [2, 5]
}
Parameter	Meaning
n_estimators	Number of trees
max_depth	Maximum depth of each tree
min_samples_split	Minimum samples required to split a node
Cell 8 — Tune Random Forest
rf_grid = GridSearchCV(
    estimator=random_forest_pipeline,
    param_grid=rf_params,
    cv=cv,
    scoring="roc_auc",
    n_jobs=1
)

rf_grid.fit(X_train, y_train)
This cell may take several minutes depending on your laptop.

Cell 9 — Compare tuned models
print(
    "Logistic Regression:",
    logistic_grid.best_score_
)

print(
    "Random Forest:",
    rf_grid.best_score_
)
Cell 10 — Select the final model
if logistic_grid.best_score_ >= rf_grid.best_score_:

    best_model = logistic_grid.best_estimator_
    model_name = "Logistic Regression"

else:

    best_model = rf_grid.best_estimator_
    model_name = "Random Forest"

print("Selected model:", model_name)
For this initial project, we are selecting the model based on cross-validation ROC-AUC.

If Session 7 showed that original features performed better, repeat the tuning using the original-feature pipeline before making the final selection.

4. Final test evaluation
Now that model selection is complete, we can use our held-out test dataset.

Cell 11 — Generate predictions
y_pred = best_model.predict(X_test)

y_probability = best_model.predict_proba(
    X_test
)[:, 1]
Cell 12 — Calculate all metrics
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1:", f1_score(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(
    y_test,
    y_probability
))
Notice that ROC-AUC uses predicted probabilities, whereas the other metrics use predicted class labels.

Cell 13 — Classification report
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Retained", "Churned"]
    )
)
This displays precision, recall, F1 score and support for each class.

Support represents the number of actual observations belonging to each class.

Cell 14 — Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print(cm)
Cell 15 — Visualise confusion matrix
plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
Cell 16 — Extract individual values
tn, fp, fn, tp = cm.ravel()

print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)
.ravel() converts the two-dimensional confusion matrix into a one-dimensional array.

Cell 17 — Generate ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)
Variable	Meaning
fpr	False Positive Rate
tpr	True Positive Rate
thresholds	Classification probability thresholds
Cell 18 — Plot ROC curve
auc = roc_auc_score(
    y_test,
    y_probability
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
The diagonal line represents random discrimination. A curve closer to the upper-left corner indicates better discrimination.

5. Save the trained model
We do not want to retrain our model every time someone opens our application.

We will save the complete fitted pipeline using Joblib.

Cell 19 — Save model
import joblib
import os

os.makedirs("../models", exist_ok=True)

joblib.dump(
    best_model,
    "../models/churn_model.joblib"
)

print("Model saved successfully")
The saved pipeline contains the fitted preprocessor and classifier, along with a reference to our feature engineering function.

Keep src/feature_engineering.py with the project because the saved pipeline may need to import it.

Cell 20 — Save evaluation metrics
import json

metrics = {
    "model": model_name,
    "accuracy": float(
        accuracy_score(y_test, y_pred)
    ),
    "precision": float(
        precision_score(y_test, y_pred)
    ),
    "recall": float(
        recall_score(y_test, y_pred)
    ),
    "f1": float(
        f1_score(y_test, y_pred)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, y_probability)
    )
}

os.makedirs("../reports", exist_ok=True)

with open("../reports/metrics.json", "w") as file:

    json.dump(metrics, file, indent=4)
Cell 21 — Load the saved model
loaded_model = joblib.load(
    "../models/churn_model.joblib"
)
Cell 22 — Verify the saved model
loaded_predictions = loaded_model.predict(
    X_test
)

assert np.array_equal(
    loaded_predictions,
    y_pred
)

print("Saved model verification passed")
This confirms that loading the model produces the same predictions.

Only load Joblib files from trusted sources because they can execute code during loading.

Session 8 independent assignment
Question	Hint
Calculate accuracy manually from confusion matrix	(tp + tn) / cm.sum()
Calculate precision manually	tp / (tp + fp)
Calculate recall manually	tp / (tp + fn)
Count incorrect predictions	fp + fn
Calculate error percentage	Incorrect predictions / total × 100
Session 8 assessment
What is a false negative?
What is the difference between precision and recall?
Why can accuracy be misleading?
What does ROC-AUC measure?
What is a hyperparameter?
What is GridSearchCV?
What is regularisation?
What does max_depth control?
Why do we save the complete pipeline?
Why should we not repeatedly tune models using the final test dataset?
Session 8 Git commit
git add notebooks/06_model_evaluation.ipynb reports/
git commit -m "Tune evaluate and validate final churn prediction model"
Session 9 — Streamlit Application and Project Completion
Task ID: P01-T009

Objective: Convert our machine learning model into a working web application.

1. What is Streamlit?
Streamlit is a Python framework for developing interactive data science and machine learning applications.

Unlike Next.js, Streamlit allows us to create an interface directly using Python without writing separate HTML, CSS or JavaScript.

Our application will contain customer input fields, churn prediction, churn probability and model performance information.

2. Final project structure
ChurnIQ/
│
├── data/
│   ├── customer_churn.csv
│   └── customer_churn_cleaned.csv
│
├── notebooks/
│   ├── 01_ml_fundamentals.ipynb
│   ├── 02_data_exploration.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_eda_feature_engineering.ipynb
│   ├── 05_model_development.ipynb
│   └── 06_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   └── feature_engineering.py
│
├── models/
│   └── churn_model.joblib
│
├── reports/
│   └── metrics.json
│
├── tests/
│   └── test_model.py
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── venv/
Create an empty __init__.py file inside src.

3. Learn Streamlit fundamentals
Function	Purpose
st.title()	Page title
st.header()	Section heading
st.write()	Display information
st.selectbox()	Dropdown menu
st.number_input()	Numerical input
st.slider()	Slider input
st.button()	Button
st.metric()	Display important numerical results
st.columns()	Create column layouts
st.error()	Display error message
st.success()	Display success message
4. Complete application code
Open your existing app.py file.

Part 1 — Import libraries and load model
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

from src.feature_engineering import create_features

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ChurnIQ",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_model():

    return joblib.load(
        BASE_DIR / "models" / "churn_model.joblib"
    )


model = load_model()
Understand the code
Path(__file__).resolve().parent identifies the project directory.

@st.cache_resource prevents Streamlit from repeatedly loading the model whenever the user interacts with an input.

Part 2 — Application heading
Continue writing in the same file.

st.title("ChurnIQ")

st.subheader(
    "Intelligent Customer Churn Prediction"
)

st.write(
    "Enter customer information to estimate "
    "the likelihood of customer churn."
)

st.divider()
Part 3 — Customer information
st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

with col2:

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

with col3:

    tenure = st.number_input(
        "Tenure in Months",
        min_value=0,
        max_value=120,
        value=12
    )
st.columns(3) divides the application into three sections horizontally.

Part 4 — Service information
st.header("Service Information")

col1, col2, col3 = st.columns(3)

with col1:

    phone = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    if phone == "No":

        multiple_lines = "No phone service"

    else:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No"]
        )

    internet = st.selectbox(
        "Internet Service",
        ["Fiber optic", "DSL", "No"]
    )


def service_input(label):

    if internet == "No":

        return "No internet service"

    return st.selectbox(
        label,
        ["Yes", "No"]
    )


with col2:

    online_security = service_input(
        "Online Security"
    )

    online_backup = service_input(
        "Online Backup"
    )

    device_protection = service_input(
        "Device Protection"
    )

with col3:

    tech_support = service_input(
        "Technical Support"
    )

    streaming_tv = service_input(
        "Streaming TV"
    )

    streaming_movies = service_input(
        "Streaming Movies"
    )
Notice that we automatically assign "No internet service" to internet-dependent services when the customer does not have internet.

This prevents inconsistent customer information.

Part 5 — Billing information
st.header("Billing Information")

col1, col2, col3 = st.columns(3)

with col1:

    contract = st.selectbox(
        "Contract Type",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col2:

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

with col3:

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=840.0
    )
Part 6 — Convert user input into a dataframe
Pay special attention here because you manually encoded InternetService in Session 5.

internet_mapping = {
    "Fiber optic": 0,
    "DSL": 1,
    "No": 2
}
customer = pd.DataFrame([{

    "gender": gender,

    "SeniorCitizen": int(senior == "Yes"),

    "Partner": partner,

    "Dependents": dependents,

    "tenure": tenure,

    "PhoneService": phone,

    "MultipleLines": multiple_lines,

    "InternetService": internet_mapping[internet],

    "OnlineSecurity": online_security,

    "OnlineBackup": online_backup,

    "DeviceProtection": device_protection,

    "TechSupport": tech_support,

    "StreamingTV": streaming_tv,

    "StreamingMovies": streaming_movies,

    "Contract": contract,

    "PaperlessBilling": paperless,

    "PaymentMethod": payment,

    "MonthlyCharges": monthly_charges,

    "TotalCharges": total_charges

}])
If your final cleaned dataset uses text values for InternetService instead of your integer mapping, replace:

"InternetService": internet_mapping[internet],
with:

"InternetService": internet,
The application input must match the format used during model training.

Part 7 — Generate predictions
st.divider()

if st.button(
    "Predict Customer Churn",
    type="primary"
):

    if tenure == 0 and total_charges != 0:

        st.error(
            "For this dataset, zero-tenure customers "
            "should have zero accumulated charges."
        )

    else:

        prediction = model.predict(customer)[0]

        probability = model.predict_proba(
            customer
        )[0, 1]

        st.header("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Churn Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Predicted Class",
                "Churn" if prediction == 1
                else "Retained"
            )

        st.progress(float(probability))

        if prediction == 1:

            st.warning(
                "This customer is predicted "
                "to be at risk of churn."
            )

        else:

            st.success(
                "This customer is predicted "
                "to remain with the company."
            )

        st.caption(
            "This is a statistical model estimate, "
            "not a guaranteed customer outcome."
        )
Understand this important line
model.predict_proba(customer)[0, 1]
0 selects the first customer.

1 selects the probability of the positive class, which is churn.

Part 8 — Display model performance
st.divider()

st.header("Model Performance")

metrics_path = BASE_DIR / "reports" / "metrics.json"

if metrics_path.exists():

    with open(metrics_path, "r") as file:

        metrics = json.load(file)

    st.write(
        "Selected Model:",
        metrics["model"]
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.2%}"
    )

    c2.metric(
        "Precision",
        f"{metrics['precision']:.2%}"
    )

    c3.metric(
        "Recall",
        f"{metrics['recall']:.2%}"
    )

    c4.metric(
        "F1 Score",
        f"{metrics['f1']:.3f}"
    )

    c5.metric(
        "ROC-AUC",
        f"{metrics['roc_auc']:.3f}"
    )

st.caption(
    "ChurnIQ | Mission 2027 | "
    "Machine Learning Portfolio Project"
)
5. Run your application offline
Open the VS Code terminal in your project root.

streamlit run app.py
Alternatively:

python -m streamlit run app.py
The application normally opens in your browser at localhost on port 8501.

Internet is not required to run the application locally.

If you modify app.py, save the file and rerun the application when prompted.

Press Ctrl+C in the terminal to stop it.

6. Test the application
Try these three customer profiles.

Attribute	Customer A	Customer B	Customer C
Tenure	2	60	0
Contract	Month-to-month	Two year	Month-to-month
Internet	Fiber optic	DSL	No
Monthly charges	95	55	25
Total charges	190	3300	0
Tech support	No	Yes	No internet service
Customer A may receive a higher churn estimate than Customer B, but the actual result depends on all input features and the trained model.

Customer C tests whether our zero-tenure feature engineering works correctly.

7. Automated model testing
Create:

tests/test_model.py
Write:

import sys
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.feature_engineering import create_features

model = joblib.load(
    ROOT / "models" / "churn_model.joblib"
)

data = pd.read_csv(
    ROOT / "data" / "customer_churn_cleaned.csv"
)

X = data.drop(columns=["Churn"])

sample = X.head(10)

predictions = model.predict(sample)

probabilities = model.predict_proba(sample)

assert len(predictions) == len(sample)

assert set(predictions).issubset({0, 1})

assert probabilities.shape == (10, 2)

assert np.isfinite(probabilities).all()

assert (
    (probabilities >= 0) &
    (probabilities <= 1)
).all()

assert np.allclose(
    probabilities.sum(axis=1),
    1
)

print("All model tests passed.")
Run:

python tests/test_model.py
Expected output:

All model tests passed.
8. Prepare your GitHub README
Use this as your initial README and replace the performance placeholders with your actual results.

ChurnIQ — Customer Churn Prediction
ChurnIQ is an end-to-end machine learning application designed to estimate customer churn using telecom customer information.

Project Objective
To identify customers who may be at risk of leaving a telecom service provider using supervised machine learning classification techniques.

Technologies Used
Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

Streamlit

Joblib

Git and GitHub

Project Workflow
Dataset exploration

Data cleaning and preprocessing

Exploratory data analysis

Feature engineering

Machine learning model development

Cross-validation and hyperparameter tuning

Model evaluation

Interactive application development

Machine Learning Models
Dummy Classifier

Logistic Regression

Decision Tree

Random Forest

Engineered Features Investigated
TenureGroup

TotalServices

AverageMonthlyCharge

ChargeDifference

Final Model Performance
Metric	Result
Selected Model	Insert actual result
Accuracy	Insert actual result
Precision	Insert actual result
Recall	Insert actual result
F1 Score	Insert actual result
ROC-AUC	Insert actual result
Application Features
Interactive customer information form

Customer churn classification

Estimated churn probability

Automated feature engineering and preprocessing

Model performance dashboard

Running the Application
Install the required dependencies:

pip install -r requirements.txt

Start the application:

streamlit run app.py

The trained model and supporting feature engineering module must be available in the project.

Dataset
IBM Telco Customer Churn dataset.

Limitations
The model is trained on a historical example dataset. Its predictions are statistical estimates and should not be treated as guaranteed outcomes or validated forecasts for a real telecom company without further evaluation.

Author
MCA Student | Mission 2027

Machine Learning Portfolio Project — P01

9. Final Git commands
Check your files:

git status
Ensure that your .gitignore contains:

venv/
__pycache__/
.ipynb_checkpoints/
.env
*.pyc
data/*.csv
Stage the project:

git add .
Review staged files:

git diff --cached --stat
Make sure you are not committing unnecessary large files or confidential information.

Commit:

git commit -m "Complete ChurnIQ end-to-end machine learning application"
When internet connectivity returns:

git push origin main
Online deployment can be completed afterwards using Streamlit Community Cloud.

Final project assessment
Before closing P01, you should be able to answer these interview questions independently.

No.	Interview question
1	Explain your ChurnIQ project.
2	Why did you choose classification?
3	How did you handle missing values?
4	What encoding techniques did you use?
5	What is data leakage?
6	Why did you use StandardScaler?
7	Why did you use stratification?
8	What insights did you obtain from EDA?
9	Explain your four engineered features.
10	How does Logistic Regression work?
11	How does Random Forest work?
12	Why did you use cross-validation?
13	Explain precision and recall.
14	What is a confusion matrix?
15	What is ROC-AUC?
16	What is hyperparameter tuning?
17	Why did you use GridSearchCV?
18	Why did you use a pipeline?
19	How does your Streamlit application work?
20	What are your project's limitations?
Mission 2027 — Offline execution schedule
Working period	Task	Duration
Period 1	Complete Session 6	1 hour
Period 2	Session 7: Model development	3 hours
Period 3	Session 8: Tuning and evaluation	2–3 hours
Period 4	Session 9: Application development	2 hours
Period 5	Testing, documentation and revision	1 hour
Final completion criteria
Session 6 feature engineering completed
All four classification models compared
Cross-validation completed
Hyperparameter tuning completed
Final test evaluation completed
Model saved and verified
Streamlit application running locally
Automated model tests passed
README completed
Git commits completed
GitHub push completed after internet restoration
Mentor's note: Save the entire response offline now. You have sufficient instructions to complete ChurnIQ without internet access, provided your libraries and dataset are already downloaded.

I have not executed your local notebook or tested this application against your exact saved dataset. Pay particular attention to your variable names, filenames and manual InternetService encoding. All model performance figures must come from your actual execution.

Once connectivity returns, we will conduct the final project review, assess your understanding and move to P02 — Advanced Pathfinding Visualizer, our second portfolio project under Mission 2027.

How to offline this?
Since you're using an iPhone, the easiest way is to save Sessions 6–9 as a PDF on your device before the internet shutdown.

Method 1 — Save as PDF on iPhone
Open this conversation in Safari using ChatGPT.
Open the conversation containing all our project sessions.
Tap the Share button in Safari.
Scroll down and select Print.
Spread two fingers apart on the print preview to open it as a PDF.
Tap the Share button again.
Select Save to Files.
Choose On My iPhone, rather than iCloud Drive.
Save it as ChurnIQ_Offline_Study_Material.pdf.
Check the PDF to ensure all sessions and code blocks are included.

Method 2 — Save on your laptop (recommended)
Since you're developing ChurnIQ in VS Code, this is more convenient for coding.

Open this conversation on your laptop.
Copy the complete response containing Sessions 7, 8 and 9.
Open your ChurnIQ project in VS Code.
Create a file named Offline_Guide.md.
Paste the entire response.
Press Ctrl + S.
Press Ctrl + Shift + V to open the formatted Markdown preview.
You can now read the explanations and copy the code directly into your Jupyter notebooks without internet.

Method 3 — I can prepare a PDF for you
I can compile everything into a single downloadable PDF containing:

Session 6 — EDA and Feature Engineering
Session 7 — Model Development
Session 8 — Evaluation and Hyperparameter Tuning
Session 9 — Streamlit Application
All code cells with explanations
Independent assignments with solutions
Technical assessments with answers
Common errors and troubleshooting
I recommend Method 3 for studying and Method 2 for coding.

Before the shutdown, enable airplane mode temporarily and verify that your saved material is accessible offline.





⋮⋮⋮⋮⋮⋮⋮⋮