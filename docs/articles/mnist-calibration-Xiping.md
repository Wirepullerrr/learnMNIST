# MNIST Digit Classification: Model Calibration

## Introduction

In this vignette, I extend the original MNIST analysis by exploring the
calibration of predicted probabilities from a logistic regression model.
While classification performance is important, I am also interested in
whether the predicted probabilities accurately reflect the observed
outcomes.

I use principal component analysis (PCA) and logistic regression to
predict whether a handwritten digit is 4. The model is trained on the
training dataset and evaluated on the independent testing dataset.

## Data Preparation

``` r

library(dslabs)
library(irlba)
library(ggplot2)
library(dplyr)

set.seed(260)

mnist <- read_mnist()
```

``` r

train_images <- mnist$train$images
test_images <- mnist$test$images

train_y <- as.integer(mnist$train$labels == 4)
test_y <- as.integer(mnist$test$labels == 4)

dim(train_images)
```

    [1] 60000   784

``` r

dim(test_images)
```

    [1] 10000   784

``` r

table(train_y)
```

    train_y
        0     1
    54158  5842 

``` r

table(test_y)
```

    test_y
       0    1
    9018  982 

## Principal Component Analysis

Following the original analysis, I use the first five principal
components to reduce the dimensionality of the MNIST dataset. I fit PCA
using only the training data and apply the same transformation to the
testing data to avoid data leakage.

``` r

pca_model <- prcomp_irlba(train_images * 1.0, n = 5)

train_pca <- as.data.frame(pca_model$x)
test_pca <- as.data.frame(
  predict(pca_model, newdata = test_images * 1.0)
)

dim(train_pca)
```

    [1] 60000     5

``` r

dim(test_pca)
```

    [1] 10000     5

## Logistic Regression

I fit a logistic regression model using the five principal components as
predictors. The fitted model is then used to estimate the probability
that each image in the testing dataset represents the digit 4.

``` r

train_data <- data.frame(y = train_y, train_pca)
test_data <- data.frame(y = test_y, test_pca)

model <- glm(y ~ ., data = train_data, family = binomial)

summary(model)
```


    Call:
    glm(formula = y ~ ., family = binomial, data = train_data)

    Coefficients:
                 Estimate Std. Error z value Pr(>|z|)
    (Intercept) -4.55e+00   4.88e-02   -93.2   <2e-16 ***
    PC1         -2.56e-03   6.46e-05   -39.6   <2e-16 ***
    PC2         -4.91e-03   6.65e-05   -73.9   <2e-16 ***
    PC3         -1.04e-03   4.56e-05   -22.9   <2e-16 ***
    PC4          3.00e-03   5.49e-05    54.7   <2e-16 ***
    PC5          1.61e-03   5.37e-05    29.9   <2e-16 ***
    ---
    Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

    (Dispersion parameter for binomial family taken to be 1)

        Null deviance: 38311  on 59999  degrees of freedom
    Residual deviance: 23856  on 59994  degrees of freedom
    AIC: 23868

    Number of Fisher Scoring iterations: 8

``` r

test_prob <- predict(
  model,
  newdata = test_data,
  type = "response"
)

summary(test_prob)
```

        Min.  1st Qu.   Median     Mean  3rd Qu.     Max.
    3.00e-07 1.16e-03 1.51e-02 1.04e-01 1.37e-01 9.27e-01 

``` r

head(test_prob)
```

            1         2         3         4         5         6
    0.1412531 0.0002389 0.0140047 0.0005431 0.4561586 0.0102744 

The average predicted probability in the testing dataset is
approximately $`0.1040`$, while the actual proportion of digit 4 is
$`0.0982`$. This suggests that the model slightly overestimates the
overall probability of digit 4. However, comparing the average
probabilities alone is not sufficient to evaluate model calibration.

## Model Calibration

To further evaluate the reliability of the predicted probabilities, I
divide the predictions into ten probability intervals. Within each
interval, I compare the average predicted probability with the actual
proportion of images representing digit 4.

``` r

calibration_data <- data.frame(
  predicted = test_prob,
  observed = test_y
)

calibration_summary <- calibration_data |>
  mutate(
    probability_group = cut(
      predicted,
      breaks = seq(0, 1, by = 0.1),
      include.lowest = TRUE
    )
  ) |>
  group_by(probability_group) |>
  summarize(
    mean_predicted = mean(predicted),
    mean_observed = mean(observed),
    n = n(),
    .groups = "drop"
  )

knitr::kable(calibration_summary, digits = 3)
```

| probability_group | mean_predicted | mean_observed |    n |
|:------------------|---------------:|--------------:|-----:|
| \[0,0.1\]         |          0.015 |         0.013 | 7093 |
| (0.1,0.2\]        |          0.147 |         0.149 | 1006 |
| (0.2,0.3\]        |          0.244 |         0.264 |  624 |
| (0.3,0.4\]        |          0.348 |         0.337 |  415 |
| (0.4,0.5\]        |          0.448 |         0.426 |  312 |
| (0.5,0.6\]        |          0.549 |         0.500 |  250 |
| (0.6,0.7\]        |          0.647 |         0.574 |  176 |
| (0.7,0.8\]        |          0.746 |         0.619 |   84 |
| (0.8,0.9\]        |          0.835 |         0.590 |   39 |
| (0.9,1\]          |          0.927 |         1.000 |    1 |

``` r

ggplot(calibration_summary,
       aes(x = mean_predicted, y = mean_observed)) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "gray50"
  ) +
  geom_line(color = "steelblue", linewidth = 1) +
  geom_point(aes(size = n), color = "steelblue") +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(
    title = "Calibration Plot for MNIST Digit 4",
    x = "Mean Predicted Probability",
    y = "Observed Proportion",
    size = "Number of Images"
  ) +
  theme_minimal()
```

![](mnist-calibration-Xiping_files/figure-html/unnamed-chunk-7-1.png)

## Brier Score

The Brier score measures the mean squared difference between the
predicted probabilities and the observed binary outcomes. A lower Brier
score indicates better overall probabilistic predictions.

``` r

brier_score <- mean((test_prob - test_y)^2)

baseline_prob <- mean(train_y)

baseline_brier <- mean((baseline_prob - test_y)^2)

brier_skill_score <- 1 - brier_score / baseline_brier

data.frame(
  Model = c("PCA Logistic Regression", "Baseline Model"),
  Brier_Score = c(brier_score, baseline_brier)
)
```

                        Model Brier_Score
    1 PCA Logistic Regression     0.06409
    2          Baseline Model     0.08856

``` r

brier_skill_score
```

    [1] 0.2763

## Interpretation

The average predicted probability is approximately $`0.1040`$, while the
actual proportion of digit 4 is $`0.0982`$. This suggests that the model
slightly overestimates the overall probability of digit 4.

From the calibration plot, I observe that the predicted probabilities
are relatively well calibrated in the lower probability ranges. However,
the model tends to overestimate probabilities in the higher ranges. For
example, in the interval between $`0.8`$ and $`0.9`$, the average
predicted probability is $`0.835`$, while the observed proportion is
only $`0.590`$.

The last probability interval contains only one observation, so its
observed proportion should be interpreted with caution.

The Brier score of the logistic regression model is $`0.0641`$, compared
with $`0.0886`$ for the baseline model. The Brier skill score of
$`0.2763`$ indicates approximately a 27.63% reduction in probabilistic
prediction error relative to the baseline. Although the model is not
perfectly calibrated, it provides better overall probability predictions
than the baseline model.

## Conclusion

In this vignette, I extended the original MNIST analysis by evaluating
the calibration of predicted probabilities from a logistic regression
model based on five principal components. Using an independent testing
dataset, I found that the model slightly overestimates the overall
probability of digit 4, but it performs substantially better than a
baseline model according to the Brier score.

This extension complements the original classification analysis by
showing that model evaluation should consider not only whether
predictions are correct, but also whether predicted probabilities are
reliable.

## AI Assistance

**Model used:** ChatGPT, GPT-6.2

I used ChatGPT to explore possible extensions to the original MNIST
analysis, understand model calibration and the Brier score, develop and
troubleshoot R code, and polish the written explanations. I ran the code
in RStudio and reviewed the resulting statistical outputs and
visualizations.
