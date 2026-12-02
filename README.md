# Water Contamination and Quality Prediction Using Weka
 
Predicting water pollution levels from sensor readings with classification models in [Weka](https://www.cs.waikato.ac.nz/ml/weka/).
 
On 1,000 hourly readings from five monitoring locations, a **Random Forest reached 98.4% accuracy (kappa 0.894)** in 10-fold cross-validation, against a 91.5% majority-class baseline. It found 71 of the 79 moderately polluted samples. No model reliably recognised the cleanest class, which has only 6 records.
 
## Contents
 
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [What separates the classes](#what-separates-the-classes)
- [Reproducing the experiments in Weka](#reproducing-the-experiments-in-weka)
- [Limitations](#limitations)
- [Future work](#future-work)
## Dataset
 
`Water_Quality_Dataset.csv` holds 1,000 hourly readings from 2024-01-01 to 2024-02-11. There are no missing values and no duplicate rows.
 
| Attribute | Type | Observed range |
|---|---|---|
| Timestamp | Date/time | Hourly, unique per row |
| Location | Nominal | L1 to L5 (about 200 records each) |
| pH | Numeric | 5.52 to 9.00 |
| Turbidity (NTU) | Numeric | 0.50 to 19.97 |
| Temperature (°C) | Numeric | 15.00 to 34.99 |
| DO (mg/L) | Numeric | 2.00 to 9.98 |
| BOD (mg/L) | Numeric | 1.01 to 9.99 |
| Lead (mg/L) | Numeric | 0.0001 to 0.0200 |
| Mercury (mg/L) | Numeric | 0.00001 to 0.0020 |
| Arsenic (mg/L) | Numeric | 0.0005 to 0.0199 |
| **Pollution_Level** | **Class (0, 1, 2)** | Target |
 
The target is heavily imbalanced:
 
| Pollution_Level | Records | Share |
|---|---|---|
| 0 | 6 | 0.6% |
| 1 | 79 | 7.9% |
| 2 | 915 | 91.5% |
 
The dataset does not define the labels. From the attribute averages, class 2 appears to be the most polluted (highest turbidity and BOD, lowest dissolved oxygen) and class 0 the cleanest. Confirm this against your own documentation if you have it.
 
## Approach
 
1. **Load** the CSV in the Weka Explorer.
2. **Remove** `Timestamp` (unique per row, no predictive value for classification).
3. **Convert** only `Pollution_Level` to nominal with `NumericToNominal`, attribute range `last`. The eight measurements stay numeric and `Location` stays nominal.
4. **Evaluate** each classifier with 10-fold stratified cross-validation on the original, imbalanced data.
| Model | Weka classifier | Settings |
|---|---|---|
| Baseline | `rules.ZeroR` | Predicts the majority class |
| Random forest | `trees.RandomForest` | Defaults (100 trees) |
| Naive Bayes | `bayes.NaiveBayes` | Defaults |
| Nearest neighbour | `lazy.IBk` | k = 5, Euclidean distance |
 
Because class 2 is 91.5% of the data, overall accuracy can mislead. Judge the models by per-class recall, precision, ROC area and kappa.
 
> **Pitfall.** An early attempt applied `NumericToNominal` to *every* attribute (the default range is `first-last`). Each measurement then became a category with hundreds of distinct values, and J48 collapsed to a single leaf that predicted class 2 for every record. Always set the attribute range to `last`.
 
## Results
 
10-fold cross-validation, 1,000 instances, no oversampling.
 
| Model | Accuracy | Kappa | Precision (weighted) | Recall (weighted) | F-measure (weighted) | ROC area (weighted) |
|---|---|---|---|---|---|---|
| ZeroR | 91.5% | 0.00 | | | | |
| **RandomForest** | **98.4%** | **0.894** | undefined | 0.984 | undefined | 0.999 |
| NaiveBayes | 93.4% | 0.401 | 0.923 | 0.934 | 0.918 | 0.972 |
| IBk (k = 5) | 91.6% | 0.315 | 0.894 | 0.916 | 0.903 | 0.834 |
 
Weka prints precision and F-measure for RandomForest as undefined because the model never predicts class 0. The ZeroR accuracy follows from predicting class 2 for every record (915 of 1,000).
 
### Per-class results
 
| Model | Class | Recall | Precision | F-measure | ROC area |
|---|---|---|---|---|---|
| RandomForest | 0 | 0.000 | undefined | undefined | 0.976 |
| RandomForest | 1 | 0.899 | 0.899 | 0.899 | 0.995 |
| RandomForest | 2 | 0.998 | 0.991 | 0.995 | 0.999 |
| NaiveBayes | 0 | 0.167 | 1.000 | 0.286 | 0.996 |
| NaiveBayes | 1 | 0.266 | 0.724 | 0.389 | 0.966 |
| NaiveBayes | 2 | 0.997 | 0.940 | 0.968 | 0.972 |
| IBk (k = 5) | 0 | 0.000 | 0.000 | 0.000 | 0.739 |
| IBk (k = 5) | 1 | 0.253 | 0.455 | 0.325 | 0.797 |
| IBk (k = 5) | 2 | 0.979 | 0.938 | 0.958 | 0.838 |
 
### Confusion matrices
 
| Model | Actual class | Predicted 0 | Predicted 1 | Predicted 2 |
|---|---|---|---|---|
| RandomForest | 0 | 0 | 6 | 0 |
| RandomForest | 1 | 0 | 71 | 8 |
| RandomForest | 2 | 0 | 2 | 913 |
| NaiveBayes | 0 | 1 | 5 | 0 |
| NaiveBayes | 1 | 0 | 21 | 58 |
| NaiveBayes | 2 | 0 | 3 | 912 |
| IBk (k = 5) | 0 | 0 | 5 | 1 |
| IBk (k = 5) | 1 | 1 | 20 | 58 |
| IBk (k = 5) | 2 | 0 | 19 | 896 |
 
### Summary
 
- **RandomForest is clearly the best model.** It is the only one that finds class 1 reliably (71 of 79), where NaiveBayes and IBk find 21 and 20.
- **NaiveBayes and IBk barely beat the baseline.** Their accuracy comes almost entirely from class 2.
- **Class 0 is not recognised.** With 6 records, RandomForest labelled all of them as class 1. The ROC areas for class 0 are still high (0.976 for RandomForest, 0.996 for NaiveBayes), so the class probabilities carry some signal.
### Weka output
## What separates the classes
 
Class means from the NaiveBayes model output:
 
| Attribute | Class 0 | Class 1 | Class 2 |
|---|---|---|---|
| pH | 7.670 | 7.290 | 7.245 |
| Turbidity (NTU) | 2.74 | 5.30 | 10.69 |
| Temperature (°C) | 21.64 | 25.57 | 24.94 |
| DO (mg/L) | 7.91 | 6.68 | 5.85 |
| BOD (mg/L) | 2.06 | 3.64 | 5.66 |
| Lead (mg/L) | 0.0052 | 0.0076 | 0.0102 |
| Mercury (mg/L) | 0.0006 | 0.0008 | 0.0010 |
| Arsenic (mg/L) | 0.0061 | 0.0077 | 0.0101 |
 
Turbidity, BOD and all three metals rise from class 0 to class 2, and dissolved oxygen falls. This agrees with class 2 being the most polluted.
 
![Scatter plots of turbidity, BOD and DO coloured by Pollution_Level](images/water_scatter_by_class.png)
 
Classes 0 and 1 occur only where turbidity is below 10 NTU and BOD is below 6 mg/L (class 0 only below 4.8 NTU and 2.8 mg/L). Class 2 covers the whole range. That region holds 253 records, of which 85 are class 0 or 1 and 168 are class 2, so the classes overlap and the minority classes are hard to separate.
 
### Margin curves
 
A margin is the probability a model gives the true class minus the highest probability it gives any other class, so a negative margin is a misclassified record.
 
| RandomForest | NaiveBayes | IBk (k = 5) |
|---|---|---|
| <img src="images/weka_margin_randomforest.png" alt="Margin curve for RandomForest"> | <img src="images/weka_margin_naivebayes.png" alt="Margin curve for NaiveBayes"> | <img src="images/weka_margin_ibk.png" alt="Margin curve for IBk"> |
 
RandomForest puts nearly every record close to +1, with a short negative tail that fits its 16 errors. NaiveBayes has a longer tail that fits its 66 errors. IBk shows discrete steps, because each prediction is a vote among five neighbours, and it has the most errors (84).
 
## Reproducing the experiments in Weka
 
1. Open Weka and choose **Explorer**.
2. **Preprocess → Open file**, and load `data/Water_Quality_Dataset.csv`. Weka should show the eight measurements as numeric.
3. Select `Timestamp` and click **Remove**.
4. Choose the filter `weka.filters.unsupervised.attribute.NumericToNominal`, set `attributeIndices` to `last`, and click **Apply**. Check that `Pollution_Level` is now nominal with counts 6, 79 and 915.
5. Open the **Classify** tab, set the class to `Pollution_Level`, and select **Cross-validation, 10 folds**.
6. Run each classifier:
   - `weka.classifiers.rules.ZeroR`
   - `weka.classifiers.trees.RandomForest`
   - `weka.classifiers.bayes.NaiveBayes`
   - `weka.classifiers.lazy.IBk -K 5`
7. Record accuracy, kappa, per-class precision, recall, F-measure and ROC area, and the confusion matrix. Right-click a run in the result list and choose **Visualize margin curve** for the margin plots.
## Limitations
 
- **Class 0 has only 6 records.** Any result for it is statistically fragile.
- **No oversampling.** Class 0 and class 1 recall reflect the original imbalance.
- **Single runs.** Each model was compared from one cross-validation run, with no significance test.
- **Short period.** The data covers about six weeks, so seasonal effects cannot be studied.
- **Likely synthetic data.** The uniform distributions and the very high RandomForest accuracy suggest the labels follow a rule applied to the measurements, so results may not carry over to real monitoring data.
- **Small sample per location.** About 200 records per site limits site-specific models.
- **Unknown label definition.** The rule used to assign `Pollution_Level` is not documented.
## Future work
 
- Apply SMOTE inside each cross-validation fold with `FilteredClassifier` and `MultiFilter` to improve class 0 and class 1 recall. Do not balance the whole dataset before cross-validation, because synthetic records then leak into the test folds and inflate the scores.
- Collect a longer, real-world dataset with more pollution events.
- Confirm the label definition against regulatory limits (for example WHO or BIS limits for heavy metals).
- Forecast short-term fluctuations in key parameters from the hourly timestamps.
- Build an alert system that flags predicted class 2 readings in near real time.
