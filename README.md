# SpendSense AI – Intelligent Personal Expense Analysis and Forecasting

**SpendSense AI** is an intelligent personal finance analytics platform built using Python, Machine Learning and Streamlit. It analyses transaction history, identifies spending patterns, detects unusual expenses, discovers recurring payments and predicts future expenses through an interactive dashboard.

---

## 1. Project Overview

SpendSense AI helps users understand their financial behaviour through data analysis and machine learning.

The application transforms transaction records into meaningful financial insights by combining machine learning algorithms, statistical analysis and rule-based recommendations.

### Key Objectives

- Analyse personal income and expense patterns.
- Understand category-wise spending behaviour.
- Detect unusual transactions using anomaly detection.
- Identify recurring bills and subscriptions.
- Forecast upcoming monthly expenses.
- Group months according to spending behaviour.
- Generate personalised recommendations.
- Present financial insights through an interactive dashboard.

---

## 2. Application Screenshots and Detailed Explanation

This section presents the different modules and interfaces of **SpendSense AI – Intelligent Personal Expense Analysis and Forecasting**. Each screenshot demonstrates a specific functionality of the application, including expense monitoring, transaction management, spending analysis, machine learning-based predictions, anomaly detection, recurring payment identification, and personalized financial recommendations.

### 2.1 Main Dashboard – Financial Overview

**Screenshot path:** `screenshots/h1.jpeg`

![SpendSense AI Main Dashboard](screenshots/h1.jpeg)

The main dashboard provides a centralized overview of the user's financial activities. It is designed to help users understand their overall financial position through key performance indicators, graphical visualizations, and spending summaries.

The dashboard displays four important financial metrics:

- **Total Expenses:** Displays the cumulative amount spent during the selected data period. This helps users understand their overall expenditure.
- **Total Income:** Represents the total recorded income and provides a comparison against expenses.
- **Net Savings:** Shows the difference between total income and total expenses. It also displays the percentage of income saved, allowing users to evaluate their saving habits.
- **Expense Forecast:** Displays the predicted expenditure for the upcoming month using the trained forecasting model.

The **Category Breakdown** section presents a doughnut chart showing how total expenses are distributed across different spending categories, such as Housing, Groceries, Shopping, Dining, Health, Utilities, and Others. The chart helps users identify which categories contribute most significantly to their overall spending.

The **Expense Trends** section visualizes monthly expenditure patterns for the major spending categories. Users can switch between different time ranges, including six months, year-to-date, and the complete available dataset. This makes it easier to identify spending fluctuations, recurring patterns, and sudden increases in particular categories.

The sidebar provides navigation to the major application modules, including Dashboard, Transactions, Categories, Segments, Unusual Expenses, Recurring Payments, Forecast, and Recommendations. It also allows users to upload their own transaction CSV file and select the preferred currency symbol.

Overall, this dashboard acts as the main entry point of SpendSense AI, combining financial summaries and analytical visualizations into a single interface.

### 2.2 Transaction Management and Filtering

**Screenshot path:** `screenshots/h2.jpeg`

![SpendSense AI Transactions Page](screenshots/h2.jpeg)

The Transactions module provides a structured interface for viewing, searching, and filtering individual financial transactions. It allows users to examine their spending records in detail rather than relying only on summarized dashboard statistics.

The page includes a search field that enables users to locate specific transactions using relevant keywords. For example, users can search for transaction descriptions such as gym membership, hospital bill, or other payment-related entries.

The transaction records can also be filtered using the available selection controls:

- **Transaction Type Filter:** Allows users to distinguish between income and expense transactions.
- **Category Filter:** Enables users to narrow down the transaction list based on a particular spending category.
- **Search Functionality:** Helps users quickly identify transactions using descriptions or related text.

The transaction table presents important information through the following columns:

- **Description:** Displays the name or description associated with the transaction.
- **Category:** Identifies the financial category to which the transaction belongs.
- **Amount:** Shows the corresponding transaction value.
- **Insight:** Displays an automatically assigned transaction indicator, such as Regular, Recurring, or Unusual.
- **Date:** Specifies the date on which the transaction occurred.

The Insight column makes the transaction page more informative by combining transaction records with analytical results. For example, repeated gym membership payments can be identified as recurring transactions, while an unusually large hospital bill can be highlighted for further review.

This module improves transaction transparency and makes it easier to investigate individual expenses, identify repeated payments, and understand the reasons behind changes in overall spending.

### 2.3 Category-Wise Monthly Expense Analysis

**Screenshot path:** `screenshots/h3.jpeg`

![SpendSense AI Category Analysis](screenshots/h3.jpeg)

The Categories module provides a detailed visualization of how expenses are distributed across different financial categories over time. Its primary purpose is to help users understand their spending composition and identify the categories that contribute most to monthly expenditure.

The main component of this page is the **Monthly Spend by Category** stacked bar chart. Each bar represents the total expenditure for a particular month, while its individual colored sections represent the contributions of different categories.

The chart includes categories such as:

- Dining
- Entertainment
- Groceries
- Health
- Housing
- Shopping
- Subscriptions
- Transport
- Travel
- Utilities

By displaying multiple categories within each monthly bar, the visualization makes it possible to compare both total monthly spending and category-level expenditure.

For example, users can identify months in which shopping expenses increased significantly or determine whether housing and grocery expenses remain relatively consistent over time.

The stacked visualization also helps reveal changes in spending composition. A month with a higher total expenditure may be influenced by one major category or by simultaneous increases across several categories.

This module is useful for identifying spending patterns, understanding category-level financial behavior, and determining which areas may require better expense management.

### 2.4 Additional Spending Analytics

**Screenshot path:** `screenshots/h4.jpeg`

![SpendSense AI Additional Spending Analytics](screenshots/h4.jpeg)

This module provides additional insights into spending behavior by examining expenditure across weekdays and comparing recent category-level spending against previous periods.

It contains two major analytical components.

**1. Spending by Weekday**

The first visualization presents a bar chart showing the distribution of expenses across the seven days of the week: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday.

The chart helps identify which days are associated with higher expenditure. By comparing the height of each bar, users can understand how their spending varies throughout the week.

For example, higher expenditure on particular weekdays may indicate regular shopping activities, travel, food purchases, or other recurring spending habits.

This analysis helps users recognize their weekly spending patterns and understand when they are more likely to spend money.

**2. Category Spending Changes**

The second component, titled **Which Categories Are Rising?**, compares the average spending of the most recent three-month period with the average spending of the preceding three-month period.

The table includes four important columns:

- **Category:** The spending category being analyzed.
- **Before:** Average monthly expenditure during the previous three-month period.
- **Now:** Average monthly expenditure during the latest three-month period.
- **Change:** Percentage increase or decrease between the two periods.

Positive percentage values indicate an increase in expenditure, while negative values indicate a reduction.

For instance, the displayed analysis highlights a significant increase in Shopping expenditure, while categories such as Transport, Dining, and Entertainment show decreases.

This comparison helps users identify rapidly increasing expenses and categories where spending has improved. It also provides useful analytical information for generating personalized financial recommendations.

### 2.5 Spending Behaviour Segmentation Using K-Means

**Screenshot path:** `screenshots/h5.jpeg`

![SpendSense AI Spending Segments](screenshots/h5.jpeg)

The Segments module applies the **K-Means clustering algorithm** to group months according to their spending behavior. Instead of examining every month independently, the system identifies groups of months that exhibit similar expenditure characteristics.

The application groups monthly spending patterns into three segments:

- **Lean Months:** Months associated with comparatively lower expenditure.
- **Typical Months:** Months representing relatively moderate or usual spending behavior.
- **High-Spend Months:** Months characterized by higher expenditure compared with the other identified groups.

The main visualization, titled **Spending Behaviour Segments (K-Means)**, displays monthly expenditure values using different colors to represent the assigned clusters.

Each bar represents a month, and its color indicates the spending segment identified by the clustering model. This allows users to observe how spending behavior changes over time and identify periods of unusually high or relatively low expenditure.

The page also displays the silhouette score, which provides an indication of how well the identified clusters are separated. In the displayed result, the silhouette score is **0.42**.

Below the chart, the **Segment Profiles** table provides a summarized description of each spending group. It includes:

- **Segment:** The name of the identified spending group.
- **Months:** The number of months assigned to that segment.
- **Average Monthly Spend:** The average expenditure calculated for the corresponding group.
- **Top Categories:** The major spending categories contributing to the group's expenditure.

For example, the displayed results show that Lean Months are mainly associated with Housing, Groceries, and Dining, whereas High-Spend Months have Shopping, Housing, and Groceries among their major categories.

This module helps users understand different spending patterns, identify high-expenditure periods, and compare their financial behavior across multiple months.

### 2.6 Unusual Expense Detection Using Isolation Forest

**Screenshot path:** `screenshots/h6.jpeg`

![SpendSense AI Unusual Expense Detection](screenshots/h6.jpeg)

The Unusual Expenses module uses the **Isolation Forest algorithm** to identify transactions that significantly differ from the user's usual spending behavior.

The objective of this module is to detect potentially unusual expenses that may require additional attention. These expenses may include large purchases, unexpected bills, expensive travel bookings, or other transactions that are considerably higher than the normal spending pattern.

The main visualization displays transaction-level observations using a scatter plot.

The chart distinguishes between two groups:

- **Normal Transactions:** Represented by blue points, indicating transactions that the model does not classify as unusual.
- **Flagged Transactions:** Represented by orange points, indicating transactions identified as unusual by the anomaly detection process.

The horizontal axis represents the transaction timeline, while the vertical axis represents the transaction amount. The visualization makes it easier to observe how flagged transactions differ from the general distribution of expenses.

In the displayed result, the model identifies **8 expenses** as unusually high for their respective spending patterns.

Isolation Forest works by isolating observations through random feature-based partitioning. Observations that can be isolated more easily are assigned higher anomaly scores and may be classified as unusual.

This module provides an additional layer of financial monitoring by helping users identify transactions that deserve closer examination.

It is important to understand that an unusual transaction does not automatically indicate fraud or an incorrect payment. A legitimate purchase, such as a laptop or an emergency medical expense, may also be flagged because it differs from the user's normal spending behavior.

### 2.7 Flagged Transactions Analysis

**Screenshot path:** `screenshots/h7.jpeg`

![SpendSense AI Flagged Transactions](screenshots/h7.jpeg)

The Flagged Transactions section provides a detailed tabular view of the transactions identified as unusual by the anomaly detection system.

While the Unusual Expenses module provides a graphical representation of detected anomalies, this section allows users to examine the individual transactions responsible for those results.

The table contains the following fields:

- **Date:** Displays the date on which the flagged transaction occurred.
- **Category:** Identifies the spending category associated with the transaction.
- **Note:** Provides a description of the transaction, such as Phone Purchase, Flight Tickets, Weekend Trip, Festival Shopping, or Hospital Bill.
- **Amount:** Displays the transaction value.
- **Z-Score:** Represents the statistical deviation of the transaction amount from the relevant spending reference.

The Z-score helps indicate how far a transaction is from the reference distribution in terms of standard deviations. A higher positive value generally indicates that the transaction amount is considerably higher than the reference level.

The displayed table contains eight flagged transactions across categories such as Shopping, Travel, Health, and Dining.

For example, a phone purchase of ₹28,500 and flight tickets costing ₹22,400 are identified as unusual transactions. Similarly, certain health-related and dining expenses are also highlighted because their values differ significantly from the corresponding spending patterns.

The system uses these results to help users investigate large or unexpected expenses.

This module improves the explainability and usability of anomaly detection by allowing users to move from a high-level visualization to the actual transaction records.

### 2.8 Recurring Payment Detection

**Screenshot path:** `screenshots/h8.jpeg`

![SpendSense AI Recurring Payments](screenshots/h8.jpeg)

The Recurring Payments module identifies repeated financial commitments such as rent, electricity bills, subscriptions, gym memberships, broadband payments, and mobile recharges.

Its purpose is to help users understand how much of their monthly expenditure is already committed to regular payments.

The page begins with three key financial indicators:

- **Fixed Monthly Cost:** Displays the estimated total monthly expenditure associated with detected recurring payments.
- **Recurring Payments:** Shows the number of recurring payment patterns identified by the system.
- **Share of Spending:** Represents the proportion of average monthly expenditure accounted for by recurring payments.

In the displayed result, the system identifies seven recurring payments with a combined fixed monthly cost of ₹16,000, representing approximately 36% of spending.

The detailed recurring payment table provides the following information:

- **Payment:** Name or description of the recurring payment.
- **Category:** Financial category associated with the payment.
- **Frequency:** Identified payment frequency, such as Monthly.
- **Typical Amount:** Usual amount associated with the payment.
- **Times:** Number of observed occurrences.
- **Last Paid:** Date of the most recent recorded payment.
- **Next Expected:** Estimated date of the next payment.
- **Per Month:** Estimated monthly contribution of the payment.

The displayed recurring payment records include House Rent, Electricity Bill, Gym Membership, Netflix, Broadband, Mobile Recharge, and Spotify.

The system identifies recurring patterns by examining transaction history, payment intervals, and consistency in transaction amounts. This functionality is based on recurring-payment detection rules rather than a separate machine learning classifier.

By identifying regular financial commitments, the module helps users estimate their essential monthly expenses, plan their available balance, and recognize subscriptions or payments that may need review.

### 2.9 Monthly Expense Forecasting Using Random Forest

**Screenshot path:** `screenshots/h9.jpeg`

![SpendSense AI Expense Forecasting](screenshots/h9.jpeg)

The Forecast module uses a **Random Forest Regression model** to estimate the user's upcoming monthly expenditure based on historical transaction patterns.

The objective is to provide an estimate of future spending so that users can plan their budgets and prepare for upcoming financial commitments.

The page presents three important forecasting indicators:

- **Predicted Expense:** Displays the estimated expenditure for the upcoming month. In the displayed result, the predicted expenditure for January 2026 is ₹45,311.
- **Likely Range:** Shows an estimated expenditure range of ₹35,860 to ₹65,583, representing the 10th to 90th percentile of the model's tree predictions.
- **Typical Error (MAE):** Displays the Mean Absolute Error obtained during evaluation on the last five unseen months. The displayed MAE is ₹13,205.

The main visualization, titled **Expense History and Forecast (Random Forest)**, compares historical monthly expenditure with the predicted future value.

The blue line represents actual monthly expenses, while the orange marker represents the forecast for the upcoming month. The vertical range around the forecast marker indicates the estimated prediction range.

The forecasting model uses engineered time-series features to identify relationships between previous spending behavior and future expenditure.

These features include:

- **Lag Features:** Previous monthly expenditure values, such as lag 1, lag 2, and lag 3.
- **Rolling Features:** Rolling statistical values calculated from previous months to capture recent spending trends.
- **Cyclical Time Features:** Month-based sine and cosine features to represent seasonal patterns.
- **Income Information:** Previous income values used as an additional input feature.

Random Forest Regression combines the predictions of multiple decision trees to generate the final expenditure estimate.

This module helps users anticipate future expenses and make more informed budgeting decisions. Since monthly spending can be affected by unexpected purchases and one-time expenses, the forecast should be interpreted as an estimate rather than a guaranteed future expenditure.

### 2.10 Model Evaluation and Feature Importance

**Screenshot path:** `screenshots/h10.jpeg`

![SpendSense AI Model Evaluation](screenshots/h10.jpeg)

This section presents the evaluation results of the monthly expense forecasting model and provides an explanation of the features that contribute most significantly to its predictions.

The **Honest Evaluation** table compares the Random Forest model against two baseline forecasting approaches.

The evaluation is performed using the last five months that were not used during model training. This provides a comparison of how the forecasting model performs on unseen monthly observations.

The table contains three models:

- **Random Forest:** The trained machine learning model used for expense prediction.
- **Same as Last Month:** A baseline method that predicts the next month's expenditure using the previous month's actual expenditure.
- **3-Month Average:** A baseline method that predicts expenditure using the average of the previous three months.

The performance is evaluated using **Mean Absolute Error (MAE)**. MAE calculates the average absolute difference between actual expenditure and predicted expenditure. A lower MAE indicates better predictive performance.

The displayed evaluation results are:

| Model | Mean Absolute Error |
|---|---:|
| Random Forest | ₹13,205 |
| Same as Last Month | ₹16,453 |
| 3-Month Average | ₹14,933 |

Based on these results, the Random Forest model achieves a lower MAE than both baseline approaches on the displayed evaluation period.

The second visualization, titled **Which Inputs Matter Most?**, displays the feature importance values obtained from the trained Random Forest model.

The chart highlights the contribution of different input features, including:

- `month_cos`
- `lag3`
- `lag2`
- `roll3`
- `lag1`
- `month_sin`
- `income_lag1`

Feature importance helps users understand which input variables contribute more strongly to the model's prediction process.

In the displayed result, the month cosine feature has the highest importance, followed by previous expenditure and rolling expenditure features.

This module improves the transparency of the forecasting system by presenting both model performance and the relative importance of its input features.

The evaluation results are specific to the dataset and test period used in this project. Since monthly expenses may contain one-time purchases and irregular spending patterns, the prediction error should be considered when interpreting the forecast.

### 2.11 Personalized Financial Recommendations

**Screenshot path:** `screenshots/h11.jpeg`

![SpendSense AI Financial Recommendations](screenshots/h11.jpeg)

The Recommendations module converts the results obtained from expense analysis into practical financial suggestions. Instead of displaying only numerical statistics and charts, it presents understandable observations that help users recognize potential areas for improving their spending habits.

The recommendations are generated using the user's transaction history, category-level spending comparisons, recurring payment information, unusual expense results, and savings calculations.

The page displays several personalized insights.

**1. Shopping Expense Increase**

The system compares the average Shopping expenditure during the latest three months with the average expenditure during the preceding three months.

In the displayed result, Shopping expenditure has increased by 752%, corresponding to approximately ₹19,643 in additional monthly spending.

The recommendation highlights this increase and encourages users to review their shopping-related transactions.

**2. Discretionary Spending Analysis**

The system identifies discretionary categories such as Dining, Entertainment, Shopping, Subscriptions, and Travel.

It calculates the proportion of total spending represented by these categories. In the displayed result, discretionary categories account for 38% of overall expenditure.

The recommendation also estimates the potential savings from reducing discretionary spending by 10%, which is approximately ₹1,690 per month.

**3. Subscription Review**

The system identifies subscription-related payments and calculates their estimated monthly cost.

The displayed recommendation identifies two subscriptions costing approximately ₹768 per month. It encourages users to review subscriptions and consider cancelling services that are no longer being used.

**4. Recurring Payment Awareness**

The system summarizes the total monthly cost associated with recurring payments.

The displayed result indicates that recurring payments account for approximately ₹16,000 per month. This amount represents a regular financial commitment that users should consider when planning their monthly budgets.

**5. Unusual Expense Awareness**

The recommendation system also uses the results from the anomaly detection module.

In the displayed result, eight unusually large expenses have been flagged, with a combined value of ₹128,900.

The system recommends planning for one-time expenses by maintaining a separate reserve or emergency fund. This can help reduce the impact of unexpected financial commitments.

**6. Overall Savings Rate**

The final recommendation evaluates the user's savings rate by comparing net savings against total income.

The displayed savings rate is 6%, and the system suggests aiming for a higher savings percentage, such as 20% or more.

Overall, this module transforms analytical results into actionable financial insights. It helps users identify increasing expenses, review recurring commitments, monitor unusual transactions, and understand opportunities to improve their savings habits.

---

## 3. Main Features

| Feature | Description | Technique |
|---|---|---|
| Expense Analysis | Analyse income, expenses and savings | Pandas |
| Spending Segmentation | Group months by spending behaviour | K-Means |
| Anomaly Detection | Identify unusual transactions | Isolation Forest and Z-score |
| Recurring Payment Detection | Identify repeated bills and subscriptions | Interval and amount regularity rules |
| Expense Forecasting | Predict next month's expenses | Random Forest Regression |
| Feature Importance | Understand influential forecasting inputs | Random Forest |
| Recommendations | Generate spending and savings suggestions | Rule-based analysis |
| Category Analytics | Analyse spending across categories | Pandas and Plotly |
| Transaction Filtering | Search and filter transaction history | Streamlit |

---

## 4. Machine Learning Methodology

SpendSense AI combines multiple machine learning and analytical approaches.

### 4.1 Spending Behaviour Segmentation – K-Means

**Objective:** Identify different monthly spending behaviour patterns.

The system aggregates monthly expenses by category and analyses the distribution of spending across categories.

K-Means clustering groups months into behaviour-based segments.

**Implementation:**
- Monthly category-wise expense aggregation.
- Spending distribution feature preparation.
- K-Means clustering.
- Silhouette score evaluation.
- Segment profiling based on average spending and dominant categories.

**Identified segments:**
- Lean Months.
- Typical Months.
- High-Spend Months.

**Evaluation:** The displayed silhouette score on the current dataset is approximately 0.42.

### 4.2 Unusual Expense Detection – Isolation Forest

**Objective:** Identify transactions that differ significantly from normal spending patterns.

Isolation Forest detects unusual observations by isolating data points that differ from the majority of the dataset.

The system also uses category-based Z-score analysis to identify unusually large expenses.

**Implementation:**
- Transaction amount analysis.
- Category-level statistical comparison.
- Isolation Forest anomaly detection.
- Z-score calculation.
- Flagged transaction generation.

**Output:**
- Normal transactions.
- Flagged transactions.
- Anomaly scores.
- Unusual expense summaries.

### 4.3 Recurring Payment Detection

**Objective:** Automatically identify repeating financial commitments.

The system analyses transaction intervals and payment amount consistency to identify recurring payments.

**Supported patterns:**
- Weekly payments.
- Monthly payments.
- Quarterly payments.
- Yearly payments.

This module uses interval and amount regularity rules rather than a trained classification model.

### 4.4 Monthly Expense Forecasting – Random Forest

**Objective:** Predict the next month's total expenses using historical spending information.

Random Forest Regression uses historical expense patterns and engineered time-series features to estimate upcoming monthly spending.

**Forecasting features include:**
- Previous month expenses.
- Lagged expense values.
- Rolling expense averages.
- Monthly cyclical features.
- Previous income information.

**Model evaluation:**

The model is evaluated using the last five unseen months and compared with two baseline approaches.

| Model | Mean Absolute Error (MAE) |
|---|---:|
| Random Forest | ₹13,205 |
| Same as Last Month | ₹16,453 |
| Three-Month Average | ₹14,933 |

Lower MAE indicates better forecasting performance. On the current dataset, Random Forest performs better than both baseline approaches.

### 4.5 Feature Importance

The Random Forest model provides feature importance values to help explain which forecasting inputs contribute most to its predictions.

The dashboard visualises:
- Month cosine.
- Lagged expense values.
- Rolling averages.
- Month sine.
- Previous income.

Feature importance describes the model's relative use of input features; it does not establish causal relationships.

---

## 5. Dataset Information

SpendSense AI supports CSV-based transaction data.

The project includes a generated sample dataset for testing and demonstration.

**Current dataset:**
- Approximately 994 transactions.
- Seven transaction fields.
- Historical records spanning multiple months.
- Income and expense entries.
- Multiple spending categories.

### Dataset Columns

| Column | Description |
|---|---|
| Date | Transaction date |
| Account | Financial account or payment source |
| Category | Main transaction category |
| Subcategory | More specific transaction classification |
| Note | Transaction description |
| Amount | Transaction amount |
| Income/Expense | Transaction type |

### Supported Categories

Dining, Entertainment, Groceries, Health, Housing, Shopping, Subscriptions, Transport, Utilities and Travel.

### Using Your Own Dataset

Users can upload their own CSV file through the dashboard sidebar.

The application supports loosely matched column names. Only Date and Amount are required by the data-loading interface; other fields provide additional analytical context.

For meaningful financial insights, include Category and Income/Expense wherever possible.

---

## 6. System Architecture

The application follows a modular architecture that separates data processing, feature engineering, model training and dashboard visualisation.

```text
                USER / CSV DATA
                       |
                       v
              DATA ACQUISITION
                       |
                       v
              DATA PREPROCESSING
                       |
                       v
              FEATURE ENGINEERING
                       |
          +------------+-------------+
          |            |             |
          v            v             v
       K-MEANS     ISOLATION       RANDOM
      CLUSTERING     FOREST        FOREST
          |            |             |
          v            v             v
      SPENDING      ANOMALY       EXPENSE
      SEGMENTS      DETECTION     FORECAST
          |            |             |
          +------------+-------------+
                       |
                       v
             RECURRING PAYMENTS
                       |
                       v
             RECOMMENDATION ENGINE
                       |
                       v
              STREAMLIT DASHBOARD
                       |
                       v
               FINANCIAL INSIGHTS
```

---

## 7. Dashboard Modules

| Module | Purpose |
|---|---|
| Dashboard | Overall summary of income, expenses, savings and trends |
| Transactions | Search, filter and review individual transactions |
| Categories | Analyse category-wise spending |
| Segments | Explore monthly spending behaviour clusters |
| Unusual Expenses | Review transactions identified as unusual |
| Recurring Payments | Identify repeated bills and subscriptions |
| Forecast | Predict upcoming expenses and evaluate forecasting performance |
| Recommendations | Generate suggestions from spending behaviour |

---

## 8. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning algorithms |
| Plotly | Interactive charts and visualisations |
| Streamlit | Web dashboard development |
| Joblib | Model persistence |
| CSV | Transaction data storage |

---

## 9. Project Structure

```text
SpendSense-AI/
│
├── app.py
├── generate_data.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── expenses.csv
│   └── injected_anomalies.csv
│
├── models/
│   ├── anomaly_detector.joblib
│   ├── expense_forecaster.joblib
│   └── month_segments.joblib
│
├── outputs/
│   ├── flagged_transactions.csv
│   └── recurring_payments.csv
│
├── screenshots/
│   ├── 1.jpeg
│   ├── 2.jpeg
│   ├── 3.jpeg
│   ├── 4.jpeg
│   ├── 5.jpeg
│   ├── 6.jpeg
│   ├── 7.jpeg
│   ├── 8.jpeg
│   ├── 9.jpeg
│   ├── 10.jpeg
│   └── 12.jpeg
│
└── src/
    ├── __init__.py
    ├── features.py
    ├── models.py
    └── preprocess.py
```

---

## 10. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- A code editor such as Visual Studio Code.

### Step 1: Clone the Repository

```bash
git clone https://github.com/shreyasudheer504-dev/SpendSense-AI.git
cd SpendSense-AI
```

### Step 2: Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Generate Sample Dataset

```bash
python generate_data.py
```

Skip this step if you want to use an existing dataset.

### Step 5: Train the Models

```bash
python train.py
```

This executes the analytical and machine learning pipeline and saves the trained models and generated reports.

### Step 6: Launch the Dashboard

```bash
python -m streamlit run app.py
```

The application will open in your browser, generally at:

`http://localhost:8501`

---

## 11. Model Evaluation and Results

The current demonstration dataset produced the following results:

| Evaluation Metric | Result |
|---|---:|
| Forecasting test months | 5 |
| Random Forest MAE | ₹13,204.60 |
| Naive baseline MAE | ₹16,453.40 |
| Three-month average MAE | ₹14,932.80 |
| K-Means silhouette score | 0.42 |
| Detected recurring payments | 7 |
| Flagged unusual expenses | 8 |

### Synthetic Anomaly Validation

| Validation Metric | Result |
|---|---:|
| Injected anomalies detected | 8/8 |
| Other transactions incorrectly flagged in this check | 0 |

These results demonstrate the pipeline's behaviour on the current generated dataset. They should not be interpreted as guaranteed real-world model performance.

### Forecast Example

The current dashboard example displays:

- Predicted January 2026 expenses: ₹45,311.
- Lower prediction estimate: ₹35,860.
- Upper prediction estimate: ₹65,583.
- Typical forecasting error (MAE): approximately ₹13,205.

Actual results may change when the dataset is replaced or the models are retrained.

---

## 12. Limitations

- Forecasting accuracy depends heavily on the amount and quality of historical transaction data.
- Monthly spending can be noisy due to occasional large purchases.
- Isolation Forest identifies statistical irregularities, not fraudulent transactions.
- Anomaly detection and recurring payment detection do not have general ground-truth labels in the provided dataset.
- Synthetic anomaly validation demonstrates pipeline behaviour but does not prove real-world accuracy.
- Recommendations are rule-based and are not generated by a conversational AI model.
- Forecasts are estimates and should not be treated as guaranteed future expenses.

---

## 13. Future Enhancements

- User authentication and individual financial profiles.
- Database integration for persistent transaction storage.
- Interactive budget planning and budget alerts.
- More advanced time-series forecasting models.
- Automatic bank statement parsing.
- Improved anomaly detection using additional transaction features.
- Personalised savings goals.
- Exportable monthly financial reports.
- Deployment to a cloud hosting platform.
- Mobile-responsive dashboard improvements.

---

## 14. Learning Outcomes

This project provided practical experience in:

- End-to-end machine learning project development.
- Data cleaning and preprocessing.
- Feature engineering for time-series forecasting.
- Unsupervised learning and clustering.
- Anomaly detection.
- Model evaluation and baseline comparison.
- Model persistence using Joblib.
- Interactive dashboard development using Streamlit.
- Data visualisation using Plotly.
- Modular Python project organisation.
- Git and GitHub version control.

---

## 15. ## Group Members

**1. Shreya Sudheer U**

**2. Lakshmi Priya P V**

**3.  Malavika P Raju**

Computer Science and Engineering

APJ Abdul Kalam Technological University (KTU)

MES College of Engineering

Computer Science Engineering Student

GitHub: [@shreyasudheer504-dev](https://github.com/shreyasudheer504-dev)

---

## 16. Project Repository

[SpendSense AI – GitHub Repository](https://github.com/shreyasudheer504-dev/SpendSense-AI)

**Spend smarter. Understand better. Plan ahead.**
