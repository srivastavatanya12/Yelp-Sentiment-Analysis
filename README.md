
# Yelp Restaurant Reviews — Sentiment Analysis & Predictive Modeling

![R](https://img.shields.io/badge/R-276DC3?style=flat-square&logo=r&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text_Mining-green?style=flat-square)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Classification-orange?style=flat-square)
![R Markdown](https://img.shields.io/badge/R_Markdown-Reporting-blue?style=flat-square)

## Project Overview

This project investigates how unstructured restaurant reviews can be transformed into meaningful insights using statistical analysis, natural language processing (NLP), machine learning, and large language models.

The analysis explores the relationship between written customer feedback and numerical star ratings, identifies words associated with positive and negative experiences, and evaluates multiple approaches to predicting review sentiment.

The project combines traditional statistical learning, lexicon-based sentiment analysis, transformer-based classification, and LLM-based aspect sentiment extraction.

## Key Highlights

| Metric | Value |
|---|---:|
| Source dataset size | Approximately 48,246 reviews |
| Restaurants in source dataset | Approximately 545 |
| Main analytical sample | 15,000 reviews |
| Sentiment dictionaries evaluated | 3 |
| Supervised model families | 4 |
| RoBERTa evaluation sample | 2,000 reviews |
| GPT evaluation sample | 200 reviews |

## Research Objectives

- Understand the distribution of reviews and ratings across restaurants.
- Identify relationships between individual review ratings and overall business ratings.
- Identify restaurants with inconsistent customer experiences.
- Extract words associated with positive and negative sentiment.
- Compare the coverage and predictive performance of sentiment dictionaries.
- Evaluate supervised learning models using different text representations.
- Explore transformer and LLM-based approaches to sentiment classification and aspect extraction.

## Dataset

The project uses a sample of Yelp restaurant review data containing both structured business information and unstructured review text.

Key variables include:

| Variable | Description |
|---|---|
| `review_id` | Unique review identifier |
| `business_id` | Restaurant identifier |
| `text` | Customer review text |
| `starsReview` | Individual review rating |
| `starsBusiness` | Overall business rating |
| `name` | Restaurant name |
| `city` | Restaurant city |
| `state` | Geographic location |
| `categories` | Business categories |
| `useful` | Useful votes |
| `funny` | Funny votes |
| `cool` | Cool votes |

The main analysis uses a random sample of 15,000 unique reviews, selected using a fixed random seed for reproducibility.

The original input CSV is required to reproduce the analysis and is not currently included in this repository.

## Analytical Workflow

```mermaid
flowchart TD
    A[Yelp Restaurant Reviews] --> B[Data Cleaning and Sampling]
    B --> C[Exploratory Data Analysis]
    B --> D[Text Preprocessing]
    D --> E[Sentiment Dictionaries]
    D --> F[Text Feature Engineering]
    E --> G[Lexicon-Based Scoring]
    F --> H[Supervised Machine Learning]
    B --> I[RoBERTa and GPT]
    G --> J[Performance Evaluation]
    H --> J
    I --> J
    C --> K[Visualizations and Insights]
    J --> K
```

## 1. Exploratory Data Analysis

The exploratory analysis examines review distribution, restaurant-level rating patterns, geographical differences, and customer experience consistency.

Restaurant-level statistics include:

- Mean and standard deviation of ratings
- Minimum and maximum ratings
- Review counts
- Top-rated and lowest-rated restaurants
- Differences between individual and aggregate business ratings

### Restaurant Rating Consistency

Standard deviation is used to measure variation in customer ratings across restaurants.

The analysis considers both the average rating and the number of reviews when examining consistency.

![Restaurant Rating Consistency](Restaurant%20Rating%20Consistency.png)

### Individual vs. Business Rating Differences

The difference between an individual review rating and the overall business rating helps identify potential disagreements between individual customer experiences and aggregate restaurant ratings.

![Rating Difference](Rating%20Difference.png)

## 2. Text Preprocessing and Feature Engineering

The review text is processed using R-based text mining techniques.

The preprocessing workflow includes:

- Duplicate review identification
- Tokenization
- Stop-word removal
- Text normalization
- Stemming and lemmatization
- Term-frequency calculation
- TF-IDF feature generation
- Sparse document-term matrix construction

Two main feature representations are evaluated:

### Dictionary-Based Features

Review terms are restricted to words appearing in predefined sentiment dictionaries.

### Broader Vocabulary Features

A broader vocabulary is constructed from lemmatized review text using a minimum document frequency of five reviews.

TF-IDF is used to represent the relative importance of terms within individual reviews.

## 3. Lexicon-Based Sentiment Analysis

Three established sentiment dictionaries are evaluated.

| Dictionary | Approach |
|---|---|
| Bing | Positive and negative word classification |
| NRC | Sentiment and emotion categories |
| AFINN | Numerical sentiment intensity scores |

The analysis compares:

- Dictionary coverage
- Matching token frequencies
- Positive and negative word distributions
- Review-level sentiment scores
- Agreement between predicted sentiment and actual star ratings

A combined vocabulary containing terms from all three dictionaries is also evaluated.

## 4. Statistical and Machine Learning Models

For supervised binary classification, review ratings are converted into sentiment labels.

| Star Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral — excluded from binary modeling |
| 4–5 stars | Positive |

The following models are implemented:

| Model | Purpose |
|---|---|
| LASSO Logistic Regression | Regularization and feature selection |
| Ridge Logistic Regression | Regularized classification benchmark |
| Random Forest | Nonlinear classification using tree ensembles |
| XGBoost | Gradient-boosted classification |

Models are evaluated using individual sentiment dictionaries, their combined vocabulary, and broader TF-IDF features.

### Model Evaluation

The modeling workflow includes:

- A 70/30 training and testing split
- Fixed random seeds
- Cross-validation for regularized logistic regression
- Five-fold cross-validation and early stopping for XGBoost
- Training-based classification threshold selection using Youden's J statistic
- Performance evaluation on held-out test observations

The following evaluation metrics are calculated:

- Accuracy
- ROC-AUC
- Sensitivity
- Specificity
- F1-score

Multiple evaluation metrics are considered because the dataset contains imbalanced sentiment classes.

Detailed experimental results and model comparisons are available in the project report.

## 5. Transformer-Based Sentiment Analysis

A pretrained RoBERTa sentiment classification model is accessed through Hugging Face Transformers using R's `reticulate` package.

**Model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`

The model is evaluated on a random sample of 2,000 unique reviews using three sentiment categories:

- Positive
- Neutral
- Negative

Predicted sentiment labels are compared against sentiment categories derived from the original Yelp ratings.

The evaluation includes classification accuracy and a confusion matrix.

## 6. Large Language Model Analysis

GPT-4o-mini is evaluated on a sample of 200 restaurant reviews for three separate analytical tasks.

### Overall Sentiment Classification

Reviews are classified into five sentiment categories ranging from very negative to very positive.

### Aspect-Based Sentiment Analysis

The model identifies customer experience aspects such as:

- Food quality
- Customer service
- Atmosphere
- Pricing

Each identified aspect is assigned a positive, negative, or neutral sentiment.

### Star Rating Prediction

The model predicts a numerical rating between one and five stars using only the review text.

Predicted ratings are evaluated against actual ratings using correlation and exact-match accuracy.

## Key Analytical Takeaways

- Numerical ratings and review text provide complementary information about customer experience.
- Restaurant-level averages can conceal variation in individual customer experiences.
- Sentiment dictionary coverage influences the information available to lexicon-based models.
- Broader vocabulary representations allow supervised models to capture domain-specific expressions.
- Transformer and LLM-based approaches provide additional opportunities for contextual and aspect-level sentiment analysis.

The methodology can be adapted to other forms of qualitative feedback, including customer surveys, course evaluations, employee feedback, and service experience assessments.

## Technology Stack

| Category | Tools |
|---|---|
| Statistical Programming | R, RStudio |
| Data Manipulation | tidyverse, dplyr, tidyr, readr |
| Visualization | ggplot2 |
| Text Mining | tidytext, textstem, SnowballC, textdata |
| Machine Learning | glmnet, ranger, randomForest, xgboost |
| Statistical Evaluation | pROC |
| Transformer Models | Hugging Face Transformers, PyTorch |
| R-Python Integration | reticulate |
| LLM Integration | OpenAI API, httr |
| Documentation | R Markdown, knitr |

## Repository Structure

```text
Yelp-Sentiment-Analysis/
|
|-- codebase_.Rmd
|-- txtMiningR_yelpRestaurantReviews.pdf
|-- Yelp Sentiment Analysis_PPT.pdf
|-- Rating Difference.png
|-- Restaurant Rating Consistency.png
`-- README.md
```

## Project Deliverables

| Deliverable | Description |
|---|---|
| [R Markdown Source Code](codebase_.Rmd) | Complete analysis and modeling workflow |
| [Detailed Analytical Report](txtMiningR_yelpRestaurantReviews.pdf) | Methodology, experimental results, and findings |
| [Project Presentation](Yelp%20Sentiment%20Analysis_PPT.pdf) | Summary of the analysis and results |
| [Rating Difference](Rating%20Difference.png) | Visualization of rating discrepancies |
| [Restaurant Rating Consistency](Restaurant%20Rating%20Consistency.png) | Restaurant-level rating variability analysis |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/srivastavatanya12/Yelp-Sentiment-Analysis.git
cd Yelp-Sentiment-Analysis
```

### 2. Install R Dependencies

Run the following command in RStudio:

```r
install.packages(c(
  "tidyverse",
  "readr",
  "dplyr",
  "tidyr",
  "ggplot2",
  "stringr",
  "tidytext",
  "SnowballC",
  "textstem",
  "textdata",
  "glmnet",
  "xgboost",
  "pROC",
  "randomForest",
  "ranger",
  "reticulate",
  "httr",
  "knitr",
  "rmarkdown"
))
```

### 3. Configure the Dataset

Obtain the original `yelpRestaurantReviews_sample.csv` dataset.

Create a `data` directory within the project and place the CSV inside it.

Update the dataset-loading statements in the R Markdown file to reference the appropriate relative path.

### 4. Configure the Python Environment (Optional)

The RoBERTa experiment requires Python, PyTorch, and Hugging Face Transformers.

```r
library(reticulate)

install_miniconda()
conda_create("r-hf")

py_install(
  c("transformers", "torch"),
  envname = "r-hf",
  method = "conda",
  pip = TRUE
)

use_condaenv("r-hf", required = TRUE)
```

### 5. Configure the OpenAI API (Optional)

The GPT experiment requires an OpenAI API key.

Store the key locally as an environment variable named `OPENAI_API_KEY` and retrieve it securely in R:

```r
api_key <- Sys.getenv("OPENAI_API_KEY")
```

API credentials should never be included in source code or committed to version control.

The traditional statistical and machine learning analysis does not require an OpenAI API key.

### 6. Run the Analysis

Open `codebase_.Rmd` in RStudio and execute the analytical sections sequentially.

The notebook was originally developed in an interactive research environment. Dataset paths, helper functions, and optional Python/API dependencies must be configured before attempting a complete reproducible run.

## Limitations and Future Improvements

- Star ratings are used as proxy labels for sentiment and may not capture mixed opinions within individual reviews.
- Lexicon-based methods may struggle with sarcasm, negation, and domain-specific expressions.
- Different feature representations may retain different subsets of reviews.
- A common fixed evaluation dataset across model families would strengthen direct performance comparisons.
- Vocabulary and TF-IDF transformations should be fitted exclusively on training data to minimize potential information leakage.
- Dependency versions and preprocessing steps could be standardized further to improve reproducibility.
- Future work could explore aspect-level evaluation using manually annotated review data.

## Author

**Tanya Srivastava**

M.S. Business Analytics | University of Illinois Chicago

Data Analytics | Statistical Modeling | Machine Learning | NLP

- [GitHub](https://github.com/srivastavatanya12)
- [Portfolio](https://tanya-portfolio-sage.vercel.app/)

## Acknowledgments

This project was developed as part of graduate-level coursework in data mining at the University of Illinois Chicago.

The analysis uses Yelp restaurant review data and open-source statistical and machine learning libraries.
