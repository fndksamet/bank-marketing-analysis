# Bank Marketing Data Analysis

## Project Overview

In this project, I analyzed a bank marketing dataset to understand which types of customers are more likely to subscribe to a deposit product.

The main goal was to explore the data, find meaningful patterns, and generate insights that could help improve marketing strategies.

---

## Dataset

The dataset includes:

- Customer information (age, job, etc.)
- Financial data (balance)
- Campaign-related variables (number of contacts, call duration)
- Previous campaign outcomes
- Target variable: `deposit` (yes / no)

---

## Tools Used

- Python
- Pandas
- Matplotlib

---

## What I Did

- Created age groups and campaign groups to make the data more interpretable
- Analyzed conversion rates across different segments (age, job)
- Combined variables (age + job) to find strong customer segments
- Compared balance levels between customers who subscribed and those who didn’t
- Analyzed how campaign frequency affects conversion
- Investigated the impact of call duration
- Examined how previous campaign outcomes influence current behavior

---

## Key Findings

- Customers aged 60+ have the highest deposit conversion rates
- Students show the highest conversion among job groups
- Blue-collar segment has relatively low conversion
- As the number of contacts increases, conversion tends to decrease
- Longer call duration is strongly associated with higher conversion
- Customers with previous successful campaign outcomes are more likely to convert again
- Customers with higher balances tend to subscribe more

---

## Modeling

I built a Logistic Regression model to predict whether a customer will subscribe to a deposit product.

The model achieved around **81% accuracy**, showing that customer features can be used to make meaningful predictions.

---

## Conclusion

This project helped me understand how to move from raw data to insights and basic predictive modeling.

Instead of only analyzing past data, I also built a model that can estimate future customer behavior, which is important for real-world business decisions.

---

## Author

This project was developed as part of my data analysis learning process using a real-world dataset.
