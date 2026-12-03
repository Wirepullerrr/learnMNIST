# MNIST Classification Error Analysis

## Introduction

This vignette extends the original MNIST classification analysis by
evaluating logistic regression on an independent test dataset and
examining misclassified handwritten digits.

## Load the data

``` r

library(dslabs)
```

    1/0 packages newly attached/loaded, see sessionInfo() for details.

``` r

set.seed(260)

mnist <- read_mnist()
inds <- sample(seq_len(nrow(mnist$train$images)), 5000)

x_train <- mnist$train$images[inds, ]
y_train <- as.integer(mnist$train$labels[inds] == 4)

x_test <- mnist$test$images
y_test <- as.integer(mnist$test$labels == 4)
```

## Principal Component Analysis

PCA is fitted using only the training data to avoid information leakage
from the test dataset.

``` r

pca <- prcomp(x_train, center = TRUE, rank. = 5)

train_pc <- as.data.frame(pca$x)
test_pc <- as.data.frame(predict(pca, newdata = x_test))
```

## Logistic Regression

``` r

train_data <- data.frame(y = y_train, train_pc)

fit <- glm(y ~ ., data = train_data, family = binomial())

prob <- predict(fit, newdata = test_pc, type = "response")

pred <- as.integer(prob >= 0.5)
```

## Model Evaluation

``` r

cm <- table(
  Actual = factor(y_test, levels = c(0, 1)),
  Predicted = factor(pred, levels = c(0, 1))
)

cm
```

          Predicted
    Actual    0    1
         0 8785  233
         1  671  311

``` r

accuracy <- mean(pred == y_test)
sensitivity <- cm[2, 2] / sum(cm[2, ])
specificity <- cm[1, 1] / sum(cm[1, ])

round(c(
  Accuracy = accuracy,
  Sensitivity = sensitivity,
  Specificity = specificity
), 4)
```

       Accuracy Sensitivity Specificity
         0.9096      0.3167      0.9742 

## Which Digits Are Misclassified?

### False Positives

These images are not digit 4 but are classified as 4.

``` r

fp <- which(y_test == 0 & pred == 1)

par(mfrow = c(2, 4), mar = c(1, 1, 3, 1))

for (i in head(fp, 8)) {
  image(
    matrix(x_test[i, ], 28)[, 28:1],
    col = gray.colors(256, start = 1, end = 0),
    axes = FALSE,
    main = paste("True:", mnist$test$labels[i])
  )
}
```

![](mnist-error-analysis_files/figure-html/unnamed-chunk-5-1.png)

### False Negatives

These images are digit 4 but are classified as other digits.

``` r

fn <- which(y_test == 1 & pred == 0)

par(mfrow = c(2, 4), mar = c(1, 1, 3, 1))

for (i in head(fn, 8)) {
  image(
    matrix(x_test[i, ], 28)[, 28:1],
    col = gray.colors(256, start = 1, end = 0),
    axes = FALSE,
    main = paste("P(4):", round(prob[i], 2))
  )
}
```

![](mnist-error-analysis_files/figure-html/unnamed-chunk-6-1.png)

## Distribution of False Positives

``` r

barplot(
  table(factor(mnist$test$labels[fp], levels = 0:9)),
  col = "steelblue",
  main = "Distribution of False Positives",
  xlab = "Actual Digit",
  ylab = "Number of Misclassified Images"
)
```

![](mnist-error-analysis_files/figure-html/unnamed-chunk-7-1.png)

## Discussion

Overall accuracy alone may not fully characterize classification
performance because most MNIST images are not digit 4.

Sensitivity and specificity provide additional information about the
model’s ability to identify digit 4 and distinguish it from other
digits.

Visualizing misclassified images helps investigate whether errors are
associated with similarities in handwriting styles. Future work could
examine whether additional principal components or alternative
classification methods improve performance.
