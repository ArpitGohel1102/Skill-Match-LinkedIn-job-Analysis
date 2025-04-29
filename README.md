## XGBoost Explanation
XGBoost stands for eXtreme Gradient Boosting. It is a machine learning algorithm used for classification and regression tasks. XGBoost builds many small decision trees and combines them to make accurate predictions. It is known for its speed, performance, and ability to handle imbalanced datasets, making it suitable for complex tasks like ghost job detection.
**How XGBoost Works:**
- Builds a simple decision tree that makes initial predictions.
- Identifies where the first tree made mistakes.
- Builds a new tree to correct the errors.
- Repeats this process multiple times.
- Combines all the trees to make the final prediction.
This method is called "Boosting" because each new tree boosts the performance of the previous ones.

**Key Concepts:**

**Decision Tree:** A structure that makes decisions based on feature values.
**Boosting:** Building models sequentially to improve performance.
**Gradient Descent:** Minimizing error step-by-step.
**Learning Rate:** How much correction each tree applies.
**Scale_Pos_Weight:** Balancing class imbalance.
**Regularization:** Preventing overfitting.

# Why XGBoost is Perfect for Ghost Job Detection:

- Handles imbalance well.
- Deals with missing data.
- Trains quickly and efficiently.
- Provides feature importance.
- Delivers high accuracy.

**Diagram of XGBoost Tree Building:** (Data & Residuals) -> Tree 1 -> Residuals -> Tree 2 -> Residuals -> Tree 3 -> Final Model Prediction
Challenges in Ghost Job Detection Project
**Challenge 1:** Labeling Ghost Jobs Reliably The dataset does not contain true labels for ghost jobs, requiring proxy labeling based on business logic.
**Challenge 2:** Handling Class Imbalance Ghost jobs are rare compared to real jobs, causing class imbalance during model training.
**Challenge 3:** Feature Extraction from Text Data Job descriptions are unstructured, requiring significant cleaning and processing to create meaningful features.
**Challenge 4:** Model Comparison Complexity Running and comparing multiple models introduces inconsistencies if preprocessing and evaluation are not standardized.
**Mitigation:** We used heuristic rules to label ghost jobs, applied SMOTE and adjusted class weights to manage imbalance, cleaned and vectorized text data using TF-IDF, and standardized preprocessing and evaluation scripts across all models.

# Tools Used and Steps Performed
**Tools:**
**Python:** Main programming language for scripting and modeling.
**pandas:** For data loading, cleaning, and manipulation.
**scikit-learn:** For preprocessing, train-test split, evaluation metrics.
**XGBoost library:** For building and training the XGBoost model.
**matplotlib and seaborn:** For data visualization and feature importance plotting.

# Steps to Perform:
**Data Preprocessing:**
- Load dataset using pandas.
- Handle missing values and clean data.
- Ghost Job Labeling:
- Define and apply business rules for labeling ghost jobs.
  
**Feature Engineering:**
Create new features like posting duration, salary range, and description length.
Encode categorical variables if necessary.

**Train-Test Split:**
Split the data into training and testing sets using stratified sampling.

**Model Building:**
Initialize XGBoost classifier with appropriate hyperparameters (including scale_pos_weight).
Train the model on training data.

**Model Evaluation:**
Predict on test data.
Evaluate using Precision, Recall, F1 Score, and Confusion Matrix.

**Feature Importance Visualization:**
Plot feature importance to explain model behavior.

**Reporting:**
Compile results and prepare evaluation reports for model comparison.

