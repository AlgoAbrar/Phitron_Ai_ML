# ML, AI, ADL and NLP Project Reference Guide

> A practical, reusable reference distilled from the `Phitron_Ai_ML` learning repository. It covers the complete workflow from problem definition and data loading to preprocessing, classical machine learning, deep learning, CNNs, RNNs, LSTMs, NLP, embeddings, transformers, evaluation, deployment, and project improvement.
>
> **How to use this document:** Start with the universal workflow, then jump to the sector that matches the new project. The sections deliberately explain not only *what* a function does, but *why* it is used, what can go wrong, and what a stronger implementation should do.

---

## 1. Repository Learning Map

The repository follows a useful progression:

1. **Python foundation:** variables, data types, conditions, loops, strings, lists, tuples, sets, dictionaries, comprehensions, functions, generators, file handling, exceptions, and object-oriented programming.
2. **Numerical computing:** NumPy arrays, shapes, dtypes, indexing, slicing, broadcasting, vectorized arithmetic, statistics, sorting, searching, and linear algebra.
3. **Data analysis:** Pandas loading, inspection, filtering, missing values, duplicates, feature creation, aggregation, and transformation.
4. **Visualization:** Matplotlib, Seaborn, Plotly, line plots, scatter plots, histograms, KDE plots, bar charts, count plots, pair plots, and relationship analysis.
5. **Machine-learning preparation:** EDA, train/test splitting, imputation, outlier treatment, encoding, scaling, pipelines, and column transformers.
6. **Supervised learning:** linear regression, logistic regression, SGD, KNN, decision trees, random forests, SVM/SVR, model selection, and evaluation.
7. **Unsupervised learning:** K-Means, inertia/SSE, DBSCAN, clustering visualization, and PCA.
8. **Deep learning fundamentals:** perceptrons, activation functions, loss functions, gradient descent, backpropagation, PyTorch tensors, automatic differentiation, modules, optimizers, datasets, and data loaders.
9. **Computer vision:** image loading, tensor conversion, CNNs, custom datasets, augmentation, GPU training, Fashion-MNIST-style classification, and plant/image projects.
10. **Advanced deep learning:** RNNs, sequence processing, LSTMs, GRUs, language modeling, text preprocessing, bag-of-words, TF-IDF, Word2Vec, and an LSTM sequence project.
11. **Applications:** Streamlit user interfaces, audio/image/video input, text summarization, quiz generation, transcription, text-to-speech, and GenAI API integration.

The notebooks contain many exploratory alternatives. For a future project, use them as a learning reference, but prefer the cleaner, leak-resistant, reproducible patterns in this guide.

---

## 2. The Universal Problem-Solving Workflow

Every AI/ML project should be approached as a sequence of decisions rather than as a sequence of model imports.

### Step 1: Define the problem precisely

Write down:

- **Business or research objective:** What decision or prediction will be improved?
- **Input:** What information is available at prediction time?
- **Target:** What exactly must be predicted?
- **Unit of prediction:** A row, customer, transaction, image, sentence, document, time window, or sequence?
- **Prediction timing:** Batch, near-real-time, or real-time?
- **Output type:** Continuous number, class, probability, ranking, generated text, label sequence, or embedding?
- **Cost of errors:** Is a false negative more harmful than a false positive?
- **Success metric:** Accuracy is rarely enough. Define the primary metric before training.
- **Constraints:** Latency, memory, interpretability, privacy, deployment environment, and labeling budget.

A useful problem statement has this form:

> Given **X**, predict **Y** for **unit U** at time **T**, optimizing **metric M**, subject to **constraints C**.

### Step 2: Establish a simple baseline

Before a complex model, build a baseline:

- Regression: predict the training-set median or mean.
- Binary classification: predict the majority class or a fixed business rule.
- Multiclass classification: majority-class classifier.
- Image classification: a small fully connected network or pretrained model with a frozen backbone.
- Text classification: TF-IDF plus logistic regression or linear SVM.
- Sequence prediction: last-value or most-frequent-token baseline.

The baseline answers whether the model is genuinely learning. If the complex model barely beats it, investigate data quality, target definition, leakage, or metric choice before adding layers.

### Step 3: Audit the data before modeling

Check:

- Shape: number of rows, columns, images, documents, and sequences.
- Schema: column names, data types, units, and descriptions.
- Duplicate rows and duplicate entities.
- Missingness by column and by target group.
- Target distribution and rare classes.
- Impossible values, out-of-range values, and inconsistent categories.
- Whether timestamps are ordered and whether future information appears in features.
- Whether multiple rows belong to the same person, device, patient, document, or image source.
- Whether train and test records are independent.

Never start by applying every available transformation. First understand the data-generating process.

### Step 4: Split correctly

For ordinary IID tabular data:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y,       # use for classification when possible
)
```

Use:

- **Stratified split** for classification so class proportions are preserved.
- **Group split** when samples from the same person, patient, customer, or document must not cross splits.
- **Time-based split** for forecasting or any setting where the future must not influence the past.
- **Nested cross-validation** when model selection and final performance estimation must be separated.

A major rule: split before learning imputation values, scaling parameters, vocabulary, feature-selection thresholds, or augmentation statistics. Fit preprocessing only on training data.

### Step 5: Build an experiment record

For every experiment record:

- Dataset version and split seed.
- Feature list and target definition.
- Preprocessing steps.
- Model architecture and hyperparameters.
- Training duration, hardware, and software versions.
- Primary and secondary metrics.
- Error examples.
- Saved model and preprocessing artifacts.

A model without its preprocessing pipeline is usually not deployable.

---

## 3. Python Foundations Used in AI Projects

### Variables and data types

Use clear names and preserve the distinction between:

- `int`: counts and discrete values.
- `float`: measurements and probabilities.
- `bool`: flags.
- `str`: categories, identifiers, and text.
- `list`: ordered mutable collection.
- `tuple`: fixed ordered collection.
- `set`: unique unordered values.
- `dict`: key-value mapping.
- `None`: absence of a value.

Do not silently mix identifiers with numerical measurements. A postal code may look numeric but usually should be treated as categorical or string data.

### Functions

A function should have one clear responsibility and should make inputs and outputs explicit.

```python
def calculate_rmse(y_true, y_pred):
    """Return root mean squared error as a scalar."""
    error = y_true - y_pred
    return (error ** 2).mean() ** 0.5
```

Function roles in ML code commonly include:

- `load_data()`: reads data and returns a predictable object.
- `clean_data()`: validates and cleans raw data.
- `split_data()`: creates the correct experimental split.
- `build_preprocessor()`: constructs a reusable preprocessing pipeline.
- `build_model()`: creates a model without hidden global state.
- `train_model()`: fits the model and records history.
- `evaluate_model()`: computes metrics and error analysis.
- `predict()`: applies the exact saved preprocessing and model.
- `save_artifacts()`: persists the model, metadata, and preprocessing object.

### Iterators and generators

Generators are useful when data is too large to load into memory. They yield one item or batch at a time. For production training, prefer a framework data loader or a generator that supports deterministic shuffling, batching, worker processes, and error handling.

### Exceptions

Use exceptions to handle expected operational failures, not to hide model bugs.

```python
try:
    df = pd.read_csv(path)
except FileNotFoundError as exc:
    raise RuntimeError(f"Dataset was not found: {path}") from exc
```

Avoid bare `except:` blocks. Log the original exception and include context.

### Object-oriented design

Classes are useful when state must persist across methods, such as a custom `Dataset`, tokenizer, estimator, or inference service. Use a class when it improves organization; do not create classes merely to wrap a few unrelated functions.

---

## 4. NumPy: Numerical and Vectorized Thinking

NumPy provides dense numerical arrays and vectorized operations.

### Core concepts

- `shape`: dimensions of the array.
- `ndim`: number of dimensions.
- `dtype`: element type and memory representation.
- `axis`: the dimension along which an operation is performed.
- broadcasting: compatible shapes are expanded conceptually without manually copying data.

```python
import numpy as np

X = np.asarray(X, dtype=np.float32)
mean = X.mean(axis=0)
std = X.std(axis=0)
X_scaled = (X - mean) / (std + 1e-8)
```

### Why vectorization is better

A Python loop processes values one at a time. A vectorized NumPy operation uses optimized low-level routines and expresses the mathematical operation more clearly. In ML, vectorization is important for matrix multiplication, distance calculations, loss functions, gradient computation, and batch processing.

### Common operations and their roles

- `np.array` / `np.asarray`: convert data into an array.
- `reshape`: change shape without changing values; verify element count.
- `flatten`: convert to one dimension, often before a dense layer.
- `transpose` / `.T`: reorder dimensions.
- `concatenate` / `stack`: combine arrays along an axis.
- `where`: conditional vectorized selection.
- `mean`, `median`, `std`, `percentile`: statistics for analysis and preprocessing.
- `dot` / `@`: matrix multiplication.
- `random`: controlled synthetic data and initialization.

### Numerical safeguards

- Use `float32` when appropriate for deep learning memory and GPU efficiency.
- Add a small epsilon to denominators and logarithms.
- Check for `NaN` and infinite values after transformations.
- Preserve shape explicitly; a `(n,)` target and `(n, 1)` target are not always interchangeable.
- Set random seeds for reproducibility, but do not assume a seed guarantees bitwise determinism across hardware.

---

## 5. Pandas and Tabular Data Preparation

Pandas is used for inspection, cleaning, transformation, and exploratory analysis.

### Load and inspect

```python
import pandas as pd

df = pd.read_csv("data.csv")
print(df.shape)
print(df.head())
df.info()
df.describe(include="all")
```

Important functions:

- `read_csv`, `read_excel`, `read_json`, `read_parquet`: data ingestion.
- `head`, `tail`, `sample`: representative inspection.
- `shape`, `columns`, `dtypes`: schema inspection.
- `info`: non-null counts and dtypes.
- `describe`: numerical and categorical summaries.
- `value_counts`: class/category frequency.
- `isna`, `notna`, `duplicated`: data-quality checks.
- `dropna`, `fillna`: missing-value operations.
- `astype`: explicit type conversion.
- `loc`, `iloc`: label-based and position-based selection.
- `groupby`, `agg`, `transform`: grouped feature creation.
- `merge`, `join`, `concat`: combining tables.
- `sort_values`: ordering.
- `apply`: custom row/column transformation; use vectorized operations when possible.

### Missing values

First determine *why* values are missing:

- MCAR: missing completely at random.
- MAR: missingness related to observed variables.
- MNAR: missingness related to the unobserved value itself.

Options:

- Drop rows only when the fraction is small and removal is defensible.
- Drop a column when it is mostly missing and has little value.
- Impute numerical values with median for skewed features or mean for approximately symmetric features.
- Impute categorical values with the most frequent category or an explicit `"Unknown"` category.
- Add a missingness indicator when the fact that a value is missing carries signal.
- Use model-based or iterative imputation only when justified and evaluated carefully.

Never calculate an imputation statistic using the full dataset before splitting.

### Duplicates and identifiers

Remove exact duplicates only after confirming they are accidental. Do not remove repeated events that are valid observations. Keep entity IDs for grouping and leakage checks, but do not automatically feed high-cardinality IDs into a model.

### Feature engineering

Good features encode real domain information:

- Date parts: year, month, day-of-week, hour.
- Ratios: per-user, per-area, or per-unit measures.
- Aggregations: historical count, mean, maximum, recency.
- Text length, word count, digit ratio, and language indicators.
- Image statistics only when they make domain sense.

For every feature ask: “Would this value be available at inference time?” If not, it is leakage.

---

## 6. Exploratory Data Analysis and Visualization

EDA is not decoration. It is how assumptions are discovered.

### Univariate analysis

For numerical variables inspect:

- Distribution and skewness.
- Range and impossible values.
- Median, quartiles, and outliers.
- Histogram and KDE plot.
- Relationship to the target.

For categorical variables inspect:

- Frequency counts.
- Rare categories.
- Missing category.
- Target rate by category.

### Bivariate and multivariate analysis

Useful plots:

- Scatter plot: numerical feature versus numerical target.
- Box plot: numerical distribution by class.
- Count plot: category frequency, optionally with a target hue.
- Bar plot: aggregated target by category.
- Correlation heatmap: linear relationships, used carefully.
- Pair plot: small feature sets only.
- KDE by class: distribution overlap.

For classification, always compare class balance and metric behavior. A beautiful plot can hide severe imbalance.

### Better EDA practice

1. Inspect raw data before cleaning.
2. State the question each plot answers.
3. Avoid plotting every column without interpretation.
4. Compare train and test distributions after splitting.
5. Check whether missingness itself differs by target.
6. Save important findings as written conclusions.
7. Treat correlation as association, not causation.

---

## 7. Preprocessing: The Reliable Scikit-Learn Pattern

The repository repeatedly uses imputation, encoding, scaling, pipelines, and column transformers. The stronger reusable form is:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

numeric_features = ["age", "income", "hours"]
categorical_features = ["city", "education"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("estimator", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )),
])
```

### What each component does

- `SimpleImputer`: learns replacement values from training data and fills missing values.
- `add_indicator=True`: adds columns indicating which values were missing.
- `StandardScaler`: transforms each numeric feature using training mean and standard deviation. Important for KNN, SVM, logistic regression, and neural networks.
- `MinMaxScaler`: maps values to a fixed range, commonly `[0, 1]`; sensitive to outliers.
- `RobustScaler`: uses median and IQR; more resistant to outliers.
- `OneHotEncoder`: converts categories into binary columns.
- `handle_unknown="ignore"`: prevents inference failure when a new category appears.
- `LabelEncoder`: usually for the target labels, not independent feature columns. For input features, prefer `OneHotEncoder` or an ordinal encoding with a meaningful order.
- `ColumnTransformer`: applies different transformations to different column groups.
- `Pipeline`: keeps transformation and model fitting together, preventing leakage and ensuring the same steps run at inference.

### Choosing a scaler

- Use **StandardScaler** when the model depends on distances, dot products, gradients, or regularization.
- Use **MinMaxScaler** when bounded ranges are useful and outliers are controlled.
- Use **RobustScaler** when heavy outliers are present.
- Tree models generally do not require scaling, although consistent pipelines can still be useful.

### Outlier handling

Methods used in the repository include Z-score and IQR.

- Z-score: `z = (x - mean) / std`. A common threshold is `|z| > 3`, but this assumes a roughly symmetric distribution.
- IQR: lower bound `Q1 - 1.5*IQR`, upper bound `Q3 + 1.5*IQR`. Better for skewed data but still not a universal rule.

Better practice:

1. Verify whether the outlier is an error or a real rare event.
2. Use domain limits where available.
3. Prefer robust models or transformations instead of blindly deleting rare records.
4. Fit thresholds only on training data.
5. Compare model performance with and without treatment.

---

## 8. Regression Problems

Regression predicts a continuous value such as price, score, demand, or age.

### Linear regression

The model is:

`ŷ = w₀ + w₁x₁ + ... + wₙxₙ`

The usual squared-error objective is:

`MSE = (1/n) Σ(yᵢ - ŷᵢ)²`

Roles:

- `LinearRegression.fit(X, y)`: estimates coefficients.
- `.predict(X)`: generates predictions.
- `.coef_`: feature weights.
- `.intercept_`: baseline offset.

The repository also implements prediction functions, cost functions, and gradient descent from scratch. This is valuable for understanding the algorithm, but production work should use tested implementations unless custom optimization is a project requirement.

### Gradient descent

For parameters `w`, update:

`w := w - learning_rate * gradient`

Important decisions:

- Learning rate too large: divergence or unstable loss.
- Learning rate too small: very slow convergence.
- Feature scaling: improves optimization when features have different magnitudes.
- Batch size: affects stability and speed.
- Stopping rule: maximum epochs, small loss change, or small gradient norm.

### SGD and regularization

`SGDRegressor` trains incrementally and can be useful for large datasets. Tune `alpha`, learning rate, and iteration count. Regularization reduces overfitting:

- L2/Ridge shrinks coefficients smoothly.
- L1/Lasso can produce sparse coefficients.
- Elastic Net combines both.

### Regression metrics

- MAE: average absolute error; easy to interpret and less sensitive to outliers.
- MSE: penalizes large errors strongly.
- RMSE: same units as target and emphasizes large errors.
- R²: proportion of variance explained; can be misleading outside the data distribution.
- MAPE: percentage error; unstable when actual values are zero or near zero.

Always report the metric in the target’s real unit where possible. Plot residuals against predictions and important features.

### Better regression approach

1. Establish mean/median baseline.
2. Inspect target skew and transform only if justified.
3. Use a leakage-safe preprocessing pipeline.
4. Compare linear, regularized linear, tree ensemble, and gradient-boosting baselines.
5. Use cross-validation appropriate to the data-generating process.
6. Inspect large residuals individually.
7. Quantify prediction uncertainty if decisions are high impact.

---

## 9. Classification Problems

Classification predicts classes or probabilities.

### Logistic regression

Logistic regression produces a probability:

`p(y=1|x) = sigmoid(wᵀx + b)`

where `sigmoid(z) = 1 / (1 + exp(-z))`.

The classification threshold need not be `0.5`. Choose it using business costs, validation data, precision/recall needs, or calibration requirements.

Roles:

- `.predict_proba(X)`: class probabilities.
- `.predict(X)`: thresholded class labels.
- `LogisticRegression(C=...)`: `C` is inverse regularization strength.
- `class_weight="balanced"`: increases the influence of minority classes.

### KNN

KNN predicts using nearby training samples.

- Requires scaling because distance is the core operation.
- `n_neighbors` controls bias/variance.
- Small `k`: flexible but noisy.
- Large `k`: smoother but may underfit.
- Prediction cost can be high for large datasets.

### Decision trees

Trees split feature space using rules. Important controls:

- `max_depth`: prevents overly complex trees.
- `min_samples_split`: controls whether a node can split.
- `min_samples_leaf`: prevents tiny leaves.
- `criterion`: split quality measure.

Trees do not require feature scaling and are interpretable, but a single tree often overfits.

### Random forests

A random forest averages many randomized trees.

- `n_estimators`: number of trees.
- `max_features`: feature subset per split.
- `max_depth`, `min_samples_leaf`: regularization.
- `class_weight`: imbalance handling.

It is a strong tabular baseline, but feature importance must be interpreted carefully. Prefer permutation importance or SHAP-style explanations over raw impurity importance when decisions matter.

### SVM and SVR

SVM finds a margin between classes; kernels allow non-linear boundaries. SVR applies the idea to regression.

- Scaling is usually essential.
- `C` controls penalty for errors.
- `gamma` controls influence radius for RBF kernels.
- `kernel` chooses linear or non-linear mapping.

SVM can be powerful on medium-sized data but may be expensive on very large datasets.

### Evaluation

Use a confusion matrix and class-specific metrics:

- Accuracy: fraction correct; poor for imbalanced classes.
- Precision: among predicted positives, how many are correct?
- Recall/sensitivity: among actual positives, how many were found?
- F1: harmonic mean of precision and recall.
- Specificity: true-negative rate.
- ROC-AUC: ranking quality across thresholds; can look optimistic under heavy imbalance.
- PR-AUC: often more informative for rare positive classes.
- Log loss: quality of predicted probabilities.
- Calibration: whether a predicted 0.8 probability is correct about 80% of the time.

Use stratified cross-validation and report confidence intervals or variation across folds when practical.

---

## 10. Hyperparameter Search and Model Selection

The repository uses `GridSearchCV`; the general pattern is:

```python
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    estimator=model,
    param_grid={
        "estimator__max_depth": [None, 5, 10],
        "estimator__min_samples_leaf": [1, 3, 10],
    },
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
)
search.fit(X_train, y_train)
```

Because the estimator is inside a pipeline, parameter names use `step__parameter`.

Better approach:

- Select the scoring metric before searching.
- Do not tune against the test set.
- Use a validation set or cross-validation for selection.
- Use randomized search when the space is large.
- Use Bayesian optimization only when experiment cost justifies it.
- Keep a simple baseline in the comparison table.
- Inspect whether a tiny metric improvement is worth added complexity and latency.

---

## 11. Unsupervised Learning

### K-Means

K-Means minimizes within-cluster squared distance. Workflow:

1. Select features and handle missing values.
2. Scale features because distance is scale-sensitive.
3. Choose candidate values of `k`.
4. Fit K-Means.
5. Inspect inertia/SSE and silhouette score.
6. Visualize clusters using original or PCA-reduced features.

Important parameters:

- `n_clusters`: number of clusters.
- `n_init`: independent initializations; use multiple runs.
- `random_state`: reproducibility.
- `max_iter`: optimization limit.

The elbow method is heuristic, not proof that one value of `k` is correct.

### DBSCAN

DBSCAN groups dense regions and identifies noise.

- `eps`: neighborhood radius.
- `min_samples`: minimum density.
- Does not require the number of clusters in advance.
- Can discover non-spherical clusters.
- Sensitive to scaling and parameter choice.
- Struggles when cluster densities vary greatly.

Use PCA or another visualization technique to inspect the result, but remember that a 2D projection can distort structure.

### PCA

PCA rotates data into orthogonal directions of maximum variance.

- Standardize first when features have different units.
- `components_`: learned directions.
- `explained_variance_ratio_`: variance represented by each component.
- `n_components`: choose by retained variance, validation performance, storage, or visualization need.

PCA is useful for visualization, denoising, compression, and reducing collinearity. It is not automatically feature selection and its components may be difficult to interpret.

---

## 12. Deep Learning Fundamentals

### Tensor thinking

A tensor is a multidimensional array. Always track:

- Batch dimension.
- Feature/channel dimension.
- Spatial dimensions for images.
- Sequence length and embedding dimension for text.
- Device: CPU or GPU.
- Data type: often `float32` for model inputs.

```python
x = x.to(device=device, dtype=torch.float32)
y = y.to(device=device)
```

### Perceptron and neural-network layer

A neuron computes:

`z = Wx + b`

then applies an activation function. A multilayer network composes affine transformations and non-linearities.

- `nn.Linear(in_features, out_features)`: dense layer.
- `nn.ReLU()`: non-linearity that preserves positive values.
- `nn.Sigmoid()`: probability-like output for binary settings, but use logits with `BCEWithLogitsLoss` when possible.
- `nn.Tanh()`: bounded symmetric activation; common in recurrent-state calculations.
- `nn.Softmax()`: converts logits to a probability distribution; do not apply it before `CrossEntropyLoss` because that loss expects raw logits.

### Loss functions

- `MSELoss`: continuous regression.
- `L1Loss`: absolute-error regression.
- `BCELoss`: binary probabilities, requires sigmoid outputs.
- `BCEWithLogitsLoss`: binary logits plus numerically stable sigmoid internally.
- `CrossEntropyLoss`: multiclass logits and integer class indices.
- Class-weighted loss: useful for imbalanced classification.

### Forward, backward, and optimizer steps

A standard training iteration:

```python
model.train()
optimizer.zero_grad(set_to_none=True)
logits = model(x_batch)
loss = criterion(logits, y_batch)
loss.backward()
optimizer.step()
```

Function roles:

- `model.train()`: enables training behavior such as dropout and batch normalization updates.
- `optimizer.zero_grad()`: clears accumulated gradients.
- `model(x)`: calls the model’s `forward` method.
- `criterion(...)`: measures error.
- `loss.backward()`: computes gradients by automatic differentiation.
- `optimizer.step()`: updates parameters.
- `model.eval()`: switches to evaluation behavior.
- `torch.no_grad()`: avoids storing gradients during evaluation.

### Training loop with validation

```python
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(xb)
        loss = criterion(output, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * xb.size(0)

    model.eval()
    with torch.no_grad():
        # calculate validation loss and metrics
        pass
```

Always track both training and validation curves. If training improves while validation worsens, the model is overfitting. If both remain poor, investigate underfitting, optimization, labels, features, or data scale.

### Optimizers

- `SGD`: simple and interpretable; momentum often helps.
- `Adam`: adaptive learning rates; strong default for many problems.
- `AdamW`: decoupled weight decay; often a better default for modern deep learning.

Tune learning rate before tuning many architecture details. Add a scheduler only when it supports a clear training strategy.

### Better deep-learning defaults

- Set seeds and record versions.
- Normalize inputs with training-set statistics.
- Use a validation split.
- Save the best validation checkpoint, not only the final epoch.
- Use early stopping.
- Track metrics outside the training loss.
- Use gradient clipping for unstable recurrent models.
- Use mixed precision when supported and tested.
- Keep the model, optimizer, epoch, metric history, and preprocessing metadata in the checkpoint.

---

## 13. PyTorch Dataset and DataLoader Design

The repository uses custom `Dataset` classes and `DataLoader` extensively.

A custom dataset normally implements:

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        # load and transform one sample
        return x, y
```

Function roles:

- `__init__`: stores file paths, labels, transforms, and configuration.
- `__len__`: tells PyTorch dataset size.
- `__getitem__`: loads and returns one training example.
- `DataLoader`: batches samples, optionally shuffles, and can use workers.

Recommended data-loader settings:

- Shuffle training data, not validation/test data.
- Use `drop_last=True` only when batch-size consistency is needed.
- Set `pin_memory=True` when transferring CPU tensors to CUDA.
- Tune `num_workers` based on the environment.
- Keep validation transforms deterministic.
- Do not apply random augmentation to validation or test data.

---

## 14. Computer Vision and CNN Projects

### Image pipeline

A robust image project normally follows:

1. Discover file paths and labels.
2. Validate that files can be opened.
3. Split by subject/source when duplicates are possible.
4. Resize or crop to a common shape.
5. Convert color channels consistently.
6. Convert to tensor.
7. Normalize using training-set or pretrained-model statistics.
8. Apply training-only augmentation.
9. Train and evaluate with class-aware metrics.

```python
from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])
```

### CNN operations

- `Conv2d`: learns local spatial filters.
- `ReLU`: adds non-linearity.
- `MaxPool2d`: reduces spatial size and provides local invariance.
- `BatchNorm2d`: stabilizes activation distributions.
- `Dropout`: regularization; use carefully in convolutional blocks.
- `AdaptiveAvgPool2d`: produces fixed-size spatial output.
- `Flatten`: converts feature maps to vectors.
- `Linear`: final classifier.

A strong modern baseline is often a pretrained CNN or vision transformer with a new classification head, rather than training a deep architecture from random initialization.

### CNN shape calculation

For a convolution:

`output = floor((input + 2*padding - dilation*(kernel_size-1) - 1)/stride + 1)`

Track shapes explicitly. Many errors come from connecting a `Linear` layer to the wrong flattened size. `AdaptiveAvgPool2d((1, 1))` reduces this fragility.

### Image-classification evaluation

Report:

- Accuracy.
- Macro F1 for class balance.
- Per-class precision and recall.
- Confusion matrix.
- Example correct and incorrect predictions.
- Calibration if probabilities are used.

For medical, safety, or minority-class problems, do not hide poor minority recall behind overall accuracy.

### Common CNN problems and fixes

- **Overfitting:** stronger augmentation, weight decay, dropout, pretrained backbone, early stopping, more data.
- **Underfitting:** larger model, better optimizer/lr, longer training, less aggressive regularization.
- **Class imbalance:** weighted loss, balanced sampler, targeted augmentation, threshold analysis.
- **Data leakage:** split by subject/source and inspect near-duplicates.
- **Wrong normalization:** use the statistics expected by the backbone or calculate them on training data.

---

## 15. RNNs, Sequence Models, and LSTMs

Sequence models process ordered data where the current output depends on previous context.

### RNN idea

At time `t`:

`hₜ = tanh(Wₓxₜ + Wₕhₜ₋₁ + b)`

`hₜ` is the hidden state. The model reuses weights across time steps.

Problems with plain RNNs:

- Vanishing gradients make long-range learning difficult.
- Exploding gradients cause unstable updates.
- Sequential computation limits parallelism.

### LSTM gates

An LSTM maintains a cell state `cₜ` and hidden state `hₜ`.

- Forget gate: decides what old information to discard.
- Input gate: decides what new information to write.
- Candidate state: proposes new content.
- Output gate: decides what becomes the hidden state.

Conceptually:

```text
f_t = sigmoid(W_f [h_{t-1}, x_t] + b_f)
 i_t = sigmoid(W_i [h_{t-1}, x_t] + b_i)
 g_t = tanh   (W_g [h_{t-1}, x_t] + b_g)
 c_t = f_t * c_{t-1} + i_t * g_t
 o_t = sigmoid(W_o [h_{t-1}, x_t] + b_o)
 h_t = o_t * tanh(c_t)
```

The cell state provides a controlled information path, making long-range dependencies easier to learn than in a basic RNN.

### PyTorch sequence conventions

An input can be represented as:

- `(sequence_length, batch_size, input_size)`, or
- `(batch_size, sequence_length, input_size)` when `batch_first=True`.

Choose one convention and use it consistently.

```python
lstm = torch.nn.LSTM(
    input_size=embedding_dim,
    hidden_size=hidden_size,
    num_layers=2,
    batch_first=True,
    dropout=0.2,
    bidirectional=False,
)
```

Outputs usually include:

- Output at every time step.
- Final hidden state.
- Final cell state.

Use the final time step for sequence classification when appropriate; use all time steps for sequence labeling or language modeling.

### LSTM training checklist

- Pad variable-length sequences.
- Use a padding index in the embedding.
- Prefer packed sequences or attention masks when lengths vary significantly.
- Clip gradients.
- Start with a small hidden size and verify the pipeline on a tiny dataset.
- Overfit a few examples intentionally to confirm that the model and labels work.
- Use teacher forcing for sequence generation, but evaluate with autoregressive inference.
- Avoid leaking future tokens into inputs.

### Better approach today

For long sequences and highly parallel training, compare LSTMs against a Transformer. LSTMs remain useful when data is limited, latency/memory is constrained, or sequential state is naturally meaningful.

---

## 16. NLP Text Preprocessing

Text preprocessing must match the model and language.

### Cleaning operations

The repository includes regular expressions, HTML removal, URL removal, punctuation handling, chat-word treatment, spelling checks, stopword removal, emoji handling, and tokenization.

Potential operations:

- Unicode normalization.
- Lowercasing when case is not meaningful.
- HTML/tag removal.
- URL and email normalization.
- User mention and hashtag handling.
- Number normalization.
- Whitespace normalization.
- Tokenization.
- Stopword removal only when it improves the task.
- Lemmatization or stemming only after validation.

Do not blindly remove punctuation, stopwords, emojis, casing, or numbers. In sentiment, toxicity, intent, and social-media tasks, these can carry signal.

### Regex roles

- Character classes select sets of characters.
- `.` matches a wildcard character.
- `*`, `+`, and `?` control repetition.
- Parentheses create groups.
- `findall` returns matches.
- `search` finds the first matching region.
- `split` divides text by a pattern.

Use compiled regular expressions for repeated processing and test them against edge cases. A regex should not be used as a complete language parser.

### Tokenization

Tokenization converts text into units. Options:

- Word tokenization: simple, but vocabulary becomes large.
- Character tokenization: handles unknown words but sequences become long.
- Subword tokenization: balances vocabulary size and unknown-word handling; standard for Transformer models.

Always save the tokenizer/vocabulary with the model.

### Text dataset split

Split before fitting vocabulary or IDF statistics. For data containing the same user/document/thread, split by group. For temporal language data, split chronologically.

---

## 17. Bag-of-Words and TF-IDF

### Bag-of-Words

Bag-of-Words represents a document by token counts. It is simple and effective for many small and medium text-classification problems.

- `CountVectorizer`: learns vocabulary and builds sparse count matrix.
- `ngram_range`: captures word phrases such as bigrams.
- `min_df` / `max_df`: removes extremely rare or extremely common tokens.
- `max_features`: controls memory.

### TF-IDF

TF-IDF reduces the weight of words appearing in many documents:

`tfidf(t,d) = tf(t,d) * idf(t)`

`TfidfVectorizer` combines vocabulary learning and transformation. It is often an excellent baseline with logistic regression or linear SVM.

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

text_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )),
    ("classifier", LogisticRegression(max_iter=1000)),
])
```

Do not fit the vectorizer on the test set. Sparse text matrices can be high-dimensional; linear models are usually more appropriate than KNN.

---

## 18. Word Embeddings and Word2Vec

Embeddings map tokens to dense vectors where related tokens may have similar geometry.

### Word2Vec concepts

- **CBOW:** predicts a target word from context words.
- **Skip-gram:** predicts context words from a target word.
- `window`: context radius.
- `vector_size`: embedding dimension.
- `min_count`: removes very rare words.
- `negative`: negative-sampling count.

Embeddings can be:

- Trained from scratch on project data.
- Initialized with pretrained vectors.
- Learned end-to-end in a neural model.

A small corpus may not produce meaningful embeddings. Use pretrained embeddings or a subword model when data is limited.

### Embedding layer

`nn.Embedding(vocab_size, embedding_dim)` maps token IDs to vectors. It does not understand semantics by itself; semantics emerge through training or pretrained weights.

Common errors:

- Passing raw strings instead of integer token IDs.
- Using the wrong vocabulary index.
- Failing to reserve special tokens such as `<pad>`, `<unk>`, `<bos>`, and `<eos>`.
- Including padding in the loss.
- Mixing tokenizer versions between training and inference.

---

## 19. Transformers and Attention

Transformers should be part of the future-project toolkit even though the repository’s strongest sequence work centers on RNN/LSTM models.

### Self-attention

For query, key, and value matrices:

`Attention(Q,K,V) = softmax(QKᵀ / sqrt(dₖ)) V`

Each token can directly attend to other tokens, which improves long-range dependency handling and allows parallel training.

### Transformer building blocks

1. Token embeddings.
2. Positional encoding or positional embeddings.
3. Multi-head self-attention.
4. Residual connection.
5. Layer normalization.
6. Feed-forward network.
7. Another residual connection and normalization.
8. Repeated encoder/decoder blocks.

### Architecture choices

- **Encoder-only:** classification, retrieval, token classification, embeddings.
- **Decoder-only:** autoregressive generation.
- **Encoder-decoder:** translation, summarization, sequence-to-sequence transformation.

### Practical Transformer workflow

1. Choose a pretrained model appropriate for the language and task.
2. Use its exact tokenizer.
3. Inspect maximum sequence length and truncation behavior.
4. Split data without leakage.
5. Fine-tune with a small learning rate and validation monitoring.
6. Use dynamic padding and attention masks.
7. Evaluate task-specific metrics and inspect qualitative errors.
8. Save model, tokenizer, label mapping, and configuration together.

### Transformer-specific risks

- Truncating important content.
- Padding without masking.
- Data leakage through duplicated text.
- Overfitting a small dataset.
- High inference memory and latency.
- Hallucination in generative tasks.
- Treating fluent output as factual output.

For a small text classification dataset, TF-IDF plus a linear model should be the baseline before fine-tuning a Transformer.

---

## 20. Sequence-to-Sequence Generation and LSTM Language Modeling

The repository’s LSTM project follows a classic pipeline: tokenize, build vocabulary, create training sequences, pad, build tensors, create a dataset/data loader, train an LSTM, and generate text.

### Training data construction

For a token sequence `[w1, w2, w3, w4]`:

- Input: `[w1]`, target: `w2`.
- Input: `[w1, w2]`, target: `w3`.
- Input: `[w1, w2, w3]`, target: `w4`.

With padding, use a padding index and ignore it in the loss.

### Teacher forcing

During training, the true previous token is supplied. During generation, the model must use its own previous prediction. This difference creates exposure bias.

Generation controls:

- Greedy decoding: choose the highest-probability token.
- Temperature: lower is more deterministic; higher is more diverse.
- Top-k: sample from the k most likely tokens.
- Top-p: sample from the smallest probability mass exceeding p.
- Repetition penalty: discourages loops.

### Better evaluation

Perplexity is useful for language modeling:

`perplexity = exp(average negative log likelihood)`

Also inspect generated samples for repetition, invalid syntax, factuality, and diversity. Accuracy alone is not enough for generation.

---

## 21. Audio, Image, Video, and GenAI Application Patterns

The repository contains small Streamlit modules for inputs and a project combining note summarization, quiz generation, image processing, audio transcription, and text-to-speech.

### Streamlit design

Separate the application into:

1. UI layer: widgets, uploads, buttons, output formatting.
2. Service layer: model/API calls.
3. Preprocessing layer: conversion and validation.
4. Persistence layer: temporary files, cached results, and logs.

Use:

- `st.file_uploader` for input files.
- `st.text_input`, `st.text_area`, `st.selectbox`, and buttons for user controls.
- `st.audio`, `st.image`, and `st.video` for outputs.
- `st.spinner` for long operations.
- `st.session_state` for persistent UI state.
- Caching for stable resources and expensive loading.

### API and GenAI function roles

A robust API function should:

1. Validate the input.
2. Build a clear prompt or request.
3. Call the model with a timeout.
4. Parse structured output.
5. Handle failures and retries safely.
6. Return a predictable object.
7. Avoid leaking credentials or raw sensitive content into logs.

For quizzes, request a strict schema such as questions, choices, answer, and explanation. Validate the response before displaying it.

For summarization, specify length, audience, language, and required sections. Do not rely on vague “summarize this” prompts for critical outputs.

For text-to-speech, generate only validated text, handle language/encoding issues, and provide a download or playback path.

### Better production approach

- Store credentials in environment variables or a secret manager.
- Never commit `.env` files.
- Add rate limits and file-size limits.
- Validate MIME type and extension.
- Remove temporary uploads after processing.
- Add content and prompt-injection defenses.
- Log request IDs and timings, not sensitive user content.
- Cache deterministic results.
- Use structured outputs and schema validation.
- Add human review for high-impact or factual outputs.

---

## 22. Model Evaluation and Error Analysis

A single score is not a complete evaluation.

### Error-analysis loop

1. Sort errors by severity or confidence.
2. Inspect representative false positives and false negatives.
3. Group errors by class, demographic, source, length, time, or data quality.
4. Determine whether the problem is label noise, missing features, preprocessing, threshold, model capacity, or distribution shift.
5. Fix one issue at a time and rerun the same evaluation.

### Calibration

A classifier can have good ranking but poor probabilities. Use calibration curves and, when needed, Platt scaling or isotonic calibration on validation data.

### Distribution shift

Monitor:

- Input feature distribution.
- Missingness rate.
- New categories or tokens.
- Prediction confidence.
- Error rate from delayed labels.
- Data source and time period.

A model that performs well on a random test split may fail after deployment if the source changes.

---

## 23. Reproducibility and Artifact Management

Save:

- Model weights or serialized estimator.
- Preprocessor and tokenizer.
- Label encoder or class mapping.
- Feature names and order.
- Training configuration.
- Random seeds.
- Dataset version/hash.
- Python and library versions.
- Evaluation report.

For PyTorch, a useful checkpoint contains:

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "epoch": epoch,
    "val_metric": val_metric,
    "config": config,
    "class_to_index": class_to_index,
}
torch.save(checkpoint, "best_model.pt")
```

Do not save only a model without its vocabulary, preprocessing parameters, or output mapping.

---

## 24. Common Failure Modes and Better Alternatives

### Data leakage

**Weak pattern:** impute, scale, select features, or build vocabulary on all data before splitting.

**Better pattern:** put learnable preprocessing inside a pipeline or fit it only on training data.

### Wrong metric

**Weak pattern:** optimize accuracy on a 1% positive class.

**Better pattern:** choose PR-AUC, recall, precision, F1, cost-weighted loss, or a threshold based on the actual objective.

### Uncontrolled notebook state

**Weak pattern:** cells run out of order and hide variables or previous transformations.

**Better pattern:** restart and run all; move reusable code into modules; keep one clear pipeline from raw input to result.

### Inconsistent train/inference preprocessing

**Weak pattern:** manually repeat scaling or tokenization in a different script.

**Better pattern:** serialize the complete pipeline/tokenizer and expose one inference function.

### Overfitting

**Weak pattern:** continue training because training loss improves.

**Better pattern:** validation curves, early stopping, augmentation, regularization, simpler model, and error analysis.

### Treating every outlier as bad data

**Weak pattern:** delete all values outside 1.5 IQR.

**Better pattern:** verify domain validity and compare robust treatment alternatives.

### Applying softmax before CrossEntropyLoss

**Weak pattern:** `softmax -> CrossEntropyLoss`.

**Better pattern:** pass raw logits directly to `CrossEntropyLoss`.

### Applying sigmoid before BCEWithLogitsLoss

**Weak pattern:** `sigmoid -> BCEWithLogitsLoss`.

**Better pattern:** pass raw logits to `BCEWithLogitsLoss`.

### Ignoring sequence dimensions

**Weak pattern:** guessing whether tensors are batch-first.

**Better pattern:** write the expected shape beside every model boundary and assert it during debugging.

### Training on duplicated images or text

**Weak pattern:** random split when near-duplicates occur.

**Better pattern:** deduplicate and split by source, subject, document, or conversation.

---

## 25. Recommended Project Structure

A future project can use:

```text
project/
├── README.md
├── pyproject.toml or requirements.txt
├── configs/
│   └── baseline.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_experiment.ipynb
├── src/
│   └── project_name/
│       ├── data.py
│       ├── preprocessing.py
│       ├── features.py
│       ├── models.py
│       ├── train.py
│       ├── evaluate.py
│       └── inference.py
├── tests/
├── artifacts/
│   ├── models/
│   ├── tokenizers/
│   └── reports/
└── app/
    └── streamlit_app.py
```

Keep notebooks for exploration and communication. Put reusable and tested logic in `src/`.

---

## 26. New Project Checklist

### Before modeling

- [ ] Problem statement and target are explicit.
- [ ] Unit of prediction is known.
- [ ] Primary metric reflects real cost.
- [ ] Data source, schema, and license are documented.
- [ ] Duplicates, missingness, and impossible values are reviewed.
- [ ] Split strategy prevents leakage.
- [ ] Baseline is recorded.

### During preprocessing

- [ ] Training-only statistics are used.
- [ ] Numeric and categorical features are treated separately.
- [ ] Unknown categories are handled.
- [ ] Text vocabulary/tokenizer is saved.
- [ ] Image normalization is consistent.
- [ ] Sequence padding is masked in loss.
- [ ] Feature order is preserved.

### During training

- [ ] Training and validation curves are tracked.
- [ ] Seed, configuration, and versions are recorded.
- [ ] Best checkpoint is saved.
- [ ] Class imbalance is addressed.
- [ ] Learning rate and batch size are reasonable.
- [ ] A small batch or tiny dataset can be overfit for debugging.

### Before deployment

- [ ] Test set was used only once for final evaluation.
- [ ] Error analysis is complete.
- [ ] Inference uses the same preprocessing.
- [ ] Model, tokenizer, labels, and configuration are packaged together.
- [ ] Input validation and size limits exist.
- [ ] Secrets are not in source control.
- [ ] Latency and memory are measured.
- [ ] Monitoring and rollback strategy exist.

---

## 27. Recommended Decision Tree for Choosing an Approach

### Tabular data

1. Start with a baseline.
2. Build a leakage-safe preprocessing pipeline.
3. Compare regularized linear model, tree ensemble, and gradient boosting.
4. Use neural networks only when data size, representation complexity, or multimodal requirements justify them.

### Text classification

1. TF-IDF plus logistic regression/linear SVM.
2. Add n-grams and tune regularization.
3. Try pretrained Transformer fine-tuning if the baseline is insufficient or semantics are complex.

### Image classification

1. Validate labels and split by source.
2. Train a simple CNN baseline.
3. Use augmentation and transfer learning.
4. Fine-tune only the upper backbone layers first, then unfreeze gradually.

### Time series or sequential records

1. Use chronological validation.
2. Create lag and rolling features as baselines.
3. Compare tree/linear models with LSTM/GRU.
4. Consider Transformers for long context and sufficient data.

### Text generation or sequence-to-sequence tasks

1. Create a tokenizer and language-model baseline.
2. Understand teacher forcing and decoding.
3. Compare an LSTM sequence model with a pretrained encoder-decoder Transformer.
4. Evaluate both automatic metrics and human/qualitative quality.

### High-impact decisions

1. Define acceptable error and fairness criteria first.
2. Prefer interpretable baselines.
3. Calibrate probabilities.
4. Document limitations and require human oversight where appropriate.

---

## 28. Final Principle

The strongest model is not automatically the deepest model. A reliable project is one where:

- the problem and target are correct,
- the split reflects deployment,
- preprocessing cannot leak information,
- the baseline is understood,
- the metric reflects the real objective,
- errors are inspected rather than hidden,
- artifacts are reproducible,
- inference matches training,
- and operational risks are addressed.

Use the repository to understand the fundamentals, then apply the improved workflow in this guide to make future ML, AI, ADL, NLP, vision, and sequence projects more reliable and maintainable.


---

## 29. Complete Notebook-by-Notebook Learning Map

This appendix records the purpose of every tracked notebook so that a future project can return to the correct example quickly. File names are preserved as they appear in the repository, including spelling variations.

### Introduction to Python and ML

| Notebook | Main learning |
|---|---|
| `Introduction_to_Python_and_ML/module_01.ipynb` | Variables, data types, input, arithmetic/logical operators, precedence, and associativity. |
| `Introduction_to_Python_and_ML/module_02.ipynb` | Conditional statements, `for` and `while` loops, `break`, and `continue`. |
| `Introduction_to_Python_and_ML/module_03.ipynb` | Strings, string methods, tokenization, split/join/formatting, lists, stacks/queues, and list comprehensions. |
| `Introduction_to_Python_and_ML/module_05.ipynb` | Tuples and sets as built-in data structures. |
| `Introduction_to_Python_and_ML/module_05_Dictionary.ipynb` | Dictionaries, dictionary views, dictionary methods, and dictionary comprehensions. |

### Month 01: Python for AI Programming

| Notebook | Main learning |
|---|---|
| `Assignment_1/assignment.ipynb` | Foundational programming exercises and NumPy-oriented assignment work. |
| `Final_Exam/final_exam.ipynb` | Integrated Python, data handling, and problem-solving questions. |
| `Mid_Term/solution.ipynb` | Mid-term programming solutions. |
| `Module_01/python_recap.ipynb` | Python recap from an AI/ML perspective: variables, conditions, loops, lists, and dictionaries. |
| `Module_02/function.ipynb` | Functions, positional/keyword arguments, return values, iterators, generators, lambda, `map`, `filter`, and `apply`. |
| `Module_03/file_handling.ipynb` | Reading/writing files, file pointers, one-open read/write patterns, exceptions, and error handling. |
| `Module_05/oop.ipynb` | Classes, attributes, methods, inheritance, multiple inheritance, polymorphism, encapsulation, and abstraction. |
| `Module_08/numpyy.ipynb` | NumPy arrays, attributes, dtypes, construction, random values, ranges, matrices, indexing, slicing, and advanced indexing. |
| `Module_09/numpy2.ipynb` | Array manipulation, arithmetic, logical functions, sorting, searching, counting, statistics, and linear algebra. |
| `Module_10/pandas.ipynb` | Loading multiple file types, DataFrame construction, indexing, columns, iteration, sorting, filtering, and transformation. |
| `Module_12/pandas2.ipynb` | String filtering, new columns, unique values, null handling, duplicates, statistical functions, and `apply`. |
| `Module_13/Data Visualization.ipynb` | Matplotlib line, scatter, histogram, bar, pie, and Pandas-based plots. |
| `Module_14/Visualization with Seaborn and plotly.ipynb` | Seaborn line, facet, histogram, KDE, count, bar, regression, pair, and joint plots; Plotly interactive plots. |

### Month 02: Machine Learning

| Notebook | Main learning |
|---|---|
| `Assignment_01/assignment01.ipynb` | Titanic-style EDA, class distribution, age analysis, gender comparison, and visualization-based observations. |
| `Assignment_02/Solve_of_ML_Assignment_02.ipynb` | House-price prediction, regression analysis, feature work, and equation-based NumPy tasks. |
| `Mid_Term/mid_term_solution.ipynb` | EDA, feature selection, regression pipeline design, and reasoning about education, capital gain, and working hours. |
| `Module_01/EDA_P_1_.ipynb` | Analytical dataset view, feature screening, statistical profiling, and univariate categorical/numerical analysis. |
| `Module_02/EDA_P_2.ipynb` | Multivariate analysis, density graphs, KDE plots, and data profiling. |
| `Module_03/feature_engineering.ipynb` | Train/test split, numerical and categorical missing-value imputation, and feature engineering. |
| `Module_06/Outlier_Handling.ipynb` | Outlier detection with Z-score and IQR. |
| `Module_07/encoding.ipynb` | Repeated outlier workflow plus categorical encoding. |
| `Module_08/robust_scalling.ipynb` | Robust scaling using statistics resistant to outliers. |
| `Module_08/scaling.ipynb` | Outlier handling, encoding, Min-Max scaling, and scaling workflow. |
| `Module_08/titanic_feature_engneering.ipynb` | Titanic feature engineering, imputation, age/fare outlier handling, encoding, scaling, and final dataset creation. |
| `Module_09/Notebook/Simple_Linear_Regression_first_part.ipynb` | Prediction function, raw-data visualization, slope/intercept experiments, and intuitive line fitting. |
| `Module_10/simple_linear_regression.ipynb` | Data preparation, prediction, cost function, cost visualization, gradient descent, and final prediction. |
| `Module_11/multiple_linear_regression.ipynb` | Multiple regression from scratch, cost, gradient descent, training, predictions, scikit-learn linear regression, and SGD regressor. |
| `Module_12/ML_pipeline.ipynb` | End-to-end student-performance prediction: loading, EDA, preprocessing, linear regression, and evaluation. |
| `Module_14/Logistic_Regression_Raw.ipynb` | Logistic regression from scratch: sigmoid, prediction, cost, gradients, and gradient descent. |
| `Module_15/EDA_P_1.ipynb` | Repeated univariate EDA workflow. |
| `Module_15/EDA_P_2.ipynb` | Repeated multivariate EDA, count plots, bar plots, KDE, scatter plots, and target profiling. |
| `Module_15/Logistic_Regression_Scikit_Learn.ipynb` | Titanic survival classification with feature engineering, splitting, outlier handling, pipelines, label encoding, training, and evaluation. |
| `Module_15/Titanic_Feature_Engineering_Completed.ipynb` | Completed Titanic preprocessing pipeline. |
| `Module_16/KNN_with_GridSearchCV.ipynb` | Wine classification, KNN preprocessing pipeline, grid-search tuning, best estimator, and evaluation. |
| `Module_16/K_Nearest_Neighbor.ipynb` | KNN intuition, plots, data loading, and feature engineering. |
| `Module_18/Decision_tree.ipynb` | Decision-tree modeling and interpretation. |
| `Module_19/Random_forest.ipynb` | Breast-cancer classification, baseline model, depth comparison, grid search, and random forest. |
| `Module_20/support_vector_machine.ipynb` | SVM classification, scaling, and support-vector decision boundaries. |
| `Module_21/KM_Clustering_Scikit.ipynb` | K-Means on Iris, inertia, SSE, and cluster analysis. |
| `Module_21/K_Means_Visual.ipynb` | Interactive/visual K-Means exploration and stepwise cluster movement. |
| `Module_22/DBSCAN.ipynb` | Synthetic data, scaling, density-based clustering, and comparison with K-Means. |
| `Module_23/pca.ipynb` | PCA for dimensionality reduction and the curse of dimensionality. |

### Month 03: Deep Learning

| Notebook | Main learning |
|---|---|
| `Assignment_01/Solution_Assignment_01.ipynb` | NeuroNav satellite-image-style classification, sigmoid, binary cross-entropy, a perceptron, training, and decision boundary. |
| `Final_Assignment/DL_Final_Exam_Solution.ipynb` | TranslateAI character recognition: image loading, preprocessing, PyTorch DataLoaders, DNN architecture, training, and evaluation analytics. |
| `Mid_Term/Solution_of_Midterm_Exam.ipynb` | Fashion recognition: dataset exploration, image visualization, class distribution, tensor preparation, DataLoaders, and neural network design. |
| `Module_01/mini_project.ipynb` | Early neural-network mini-project exploration. |
| `Module_01/non_linear_pattern.ipynb` | Non-linear pattern generation and neural classification. |
| `Module_02/2_perceptron.ipynb` | Biological neuron, perceptron, derivation, AND/OR/XOR behavior, saving/loading, and decision-boundary analysis. |
| `Module_04/gradient_descent.ipynb` | Gradient descent intuition and implementation. |
| `Module_05/3_activation_functions.ipynb` | Sigmoid, tanh, ReLU, Leaky ReLU, ELU, SELU, Swish, Softplus, Softsign, hard sigmoid, and derivatives. |
| `Module_09/backprop_using_pytorch.ipynb` | Weight initialization, forward propagation, and backpropagation in PyTorch. |
| `Module_10/pytorch_autograd.ipynb` | Tensors, computational graphs, automatic differentiation, gradients, and graph behavior. |
| `Module_11/pytorch_training_pipeline.ipynb` | Train/test preparation, scaling, label encoding, NumPy-to-tensor conversion, model definition, training, and evaluation. |
| `Module_12/nn_module.ipynb` | Building models with `nn.Module`, successive versions, and extra module experiments. |
| `Module_12/pytorch_training_pipeline_updated.ipynb` | Refined PyTorch pipeline: imports, split, tensors, model, parameters, training, evaluation, and summary. |
| `Module_13/batch_vs_stochastic.ipynb` | Batch, stochastic, and mini-batch gradient descent behavior and convergence. |
| `Module_15/dataset_and_dataloader_demo.ipynb` | Dataset/DataLoader mechanics. |
| `Module_15/pytorch_training_pipeline_with_dataset_dataloader_class.ipynb` | Reusable custom dataset, DataLoader, model, training versions, evaluation, and improved pipeline. |
| `Module_16/ann_fashion_mnist_pytorch_gpu.ipynb` | Fashion-MNIST ANN with GPU-aware PyTorch training. |
| `Module_16/ann_project_with_cpu.ipynb` | CPU ANN project, custom dataset, model definition, graphs, and evaluation. |
| `Module_17/vanishing_gradient_problem.ipynb` | Vanishing-gradient behavior and why activation/model choices matter. |
| `Module_18/Normalization.ipynb` | Normalization concepts and numerical scaling. |
| `Module_18/Standardization.ipynb` | Standardization using mean and standard deviation. |
| `Module_18/data_scaling_example_pytorch.ipynb` | Applying scaling in a PyTorch data pipeline. |
| `Module_19/ann_fashion_mnist_pytorch_gpu_optimized_with_batchNorm.ipynb` | GPU ANN optimization and BatchNorm improvements. |

### Month 04: Advanced Deep Learning and NLP

| Notebook | Main learning |
|---|---|
| `Final_Exam/Solutio_of_Advance_Deep_Learning_Final_Exam.ipynb` | RNN single-step propagation, unrolling, PyTorch RNN, tanh derivative, recurrent gradients, and LSTM gates/cell updates. |
| `Mid_Exam/Solution_of_Advance_DL_Mid_Term_Exam_Question.ipynb` | Detailed CNN theory: local connectivity, weight sharing, convolution, activation, pooling, flattening, fully connected layers, and age-group classification. |
| `Module_01/image.ipynb` | Image representation and image-processing foundations. |
| `Module_03/cnn_project.ipynb` | Dataset download, transforms, custom image dataset, class-to-label mapping, and PyTorch image input. |
| `Module_05/RNN_using_pytorch.ipynb` | RNN construction and PyTorch sequence processing. |
| `Module_07/simple_gk_answring_system_using_rnn.ipynb` | Vocabulary formation, text-to-index conversion, Dataset/DataLoader, RNN architecture, and prediction. |
| `Module_12/Module__regex.ipynb` | Character sets, escape sequences, digit classes, wildcard, repetition, groups, `findall`, `search`, and `split`. |
| `Module_13/module_text_preprocessing.ipynb` | HTML/URL/punctuation removal, chat-word conversion, spelling, stopwords, emojis, tokenization, NLTK, and spaCy. |
| `Module_14/bag_of_words.ipynb` | Count-based document representation. |
| `Module_14/tfidf.ipynb` | TF-IDF representation and text features. |
| `Module_15/word2vec_demo.ipynb` | Word2Vec concepts and embedding generation. |
| `Project_01/module.ipynb` | Tokenization, vocabulary, sentence extraction, sequence construction, padding, tensor conversion, Dataset, and DataLoader. |
| `Project_01/whole_lstm_project.ipynb` | Full text sequence project: vocabulary, sequences, padding, tensors, Dataset/DataLoader, LSTM cell, training, prediction, automatic generation, and accuracy. |

### Python problem-solving notebook

| Notebook | Main learning |
|---|---|
| `Python_Problem_Solving/Phitron_Problems/Week1.ipynb` | Small programming and conceptual exercises that reinforce conditionals, arithmetic, and problem decomposition. |

---

## 30. Basic End-to-End Starter Templates

These templates are intentionally compact. Start from one, then add domain-specific logic. Do not paste an entire notebook into production without refactoring it into functions and tests.

### 30.1 Tabular classification template

```python
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

DATA = Path("data/raw/train.csv")
TARGET = "target"

df = pd.read_csv(DATA)
X = df.drop(columns=[TARGET])
y = df[TARGET]

numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), categorical),
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)
print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
joblib.dump(pipeline, "artifacts/tabular_classifier.joblib")
```

### 30.2 Tabular regression template

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Build numeric/categorical preprocessing exactly as in the classification template.
# Replace the estimator with a regression model and choose a regression metric.
model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge(alpha=1.0)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", root_mean_squared_error(y_test, pred))
```

### 30.3 Text classification baseline

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, stratify=labels, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
    )),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
```

### 30.4 Minimal PyTorch classification template

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

X_tensor = torch.tensor(X_train, dtype=torch.float32)
y_tensor = torch.tensor(y_train, dtype=torch.long)
loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=64, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = nn.Sequential(
    nn.Linear(X_tensor.shape[1], 128),
    nn.ReLU(),
    nn.Dropout(0.2),
    nn.Linear(128, num_classes),
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

for epoch in range(20):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
```

### 30.5 Minimal CNN template

```python
class SmallCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

`AdaptiveAvgPool2d` is preferred over manually calculating a fragile flattened dimension. For a serious image project, compare this baseline with transfer learning.

### 30.6 Minimal LSTM classifier template

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes,
                 padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=padding_idx
        )
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids)
        outputs, (hidden, cell) = self.lstm(embedded)
        # hidden: [directions, batch, hidden_dim]
        final = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(final)
```

For variable-length text, use lengths and packed sequences or an attention mask. Do not let padding tokens dominate the representation.

### 30.7 Inference wrapper template

```python
class Predictor:
    def __init__(self, preprocessor, model, label_map=None):
        self.preprocessor = preprocessor
        self.model = model
        self.label_map = label_map

    def predict(self, raw_input):
        features = self.preprocessor.transform(raw_input)
        output = self.model.predict(features)
        if self.label_map is not None:
            return [self.label_map[int(i)] for i in output]
        return output
```

The wrapper should validate required columns, data types, missing values, sequence length, image mode, and output shape before returning a prediction.

---

## 31. Debugging Playbook

### If a model produces only one class

1. Check target distribution.
2. Check that labels are encoded correctly.
3. Check the final layer output size.
4. Check class weights or sampling.
5. Inspect predicted probabilities rather than only labels.
6. Lower or tune the decision threshold.
7. Verify that the loss matches the target format.

### If the loss becomes `NaN`

1. Check input data for `NaN` and infinity.
2. Check the learning rate.
3. Check logarithm and division operations.
4. Use a numerically stable loss such as `BCEWithLogitsLoss`.
5. Check for exploding gradients.
6. Use gradient clipping.
7. Verify normalization and dtype.

### If training accuracy is high but validation accuracy is poor

1. Check duplicate and near-duplicate leakage in the split.
2. Reduce model capacity.
3. Add regularization or augmentation.
4. Get more representative data.
5. Check whether validation distribution differs from training.
6. Use early stopping and save the best checkpoint.

### If a PyTorch tensor shape fails

Print shapes at every boundary:

```python
print("input:", x.shape)
print("after embedding:", embedded.shape)
print("after recurrent layer:", output.shape)
print("logits:", logits.shape)
```

Then write the expected shape in a comment, for example:

```python
# x: [batch, sequence_length]
# embedded: [batch, sequence_length, embedding_dim]
# logits: [batch, num_classes]
```

### If a notebook works only after running cells in a strange order

Restart the kernel and run all cells. Then:

- Move imports to the beginning.
- Put reusable functions/classes in a `.py` module.
- Remove hidden global variables.
- Make data paths explicit.
- Add assertions after each preprocessing stage.
- Save a clean final notebook separately from exploratory work.

---

## 32. Deeper Audit Notes and Limitations

The second audit parsed all **84 notebooks**, all **2,108 code cells**, and all repository source files. It found **12 notebook cells with syntax or state-related issues**. These are educational artifacts, incomplete code cells, or cells containing non-Python material, not evidence that the whole repository is invalid. The affected notebooks are:

- `Month_03_Deep_Learning/Module_05/3_activation_functions.ipynb`
- `Month_03_Deep_Learning/Module_11/pytorch_training_pipeline.ipynb`
- `Month_03_Deep_Learning/Module_12/nn_module.ipynb`
- `Month_03_Deep_Learning/Module_12/pytorch_training_pipeline_updated.ipynb`
- `Month_03_Deep_Learning/Module_15/pytorch_training_pipeline_with_dataset_dataloader_class.ipynb`
- `Month_04_Advance_Deep_Learning/Final_Exam/Solutio_of_Advance_Deep_Learning_Final_Exam.ipynb`
- `Month_04_Advance_Deep_Learning/Module_07/simple_gk_answring_system_using_rnn.ipynb`
- `Month_04_Advance_Deep_Learning/Module_15/word2vec_demo.ipynb`
- `Month_04_Advance_Deep_Learning/Project_01/module.ipynb`
- `Month_04_Advance_Deep_Learning/Project_01/whole_lstm_project.ipynb`

For future work, treat every notebook as a learning artifact that may require cell-order cleanup, dependency installation, path adjustment, and syntax repair before reuse. The guide therefore separates the repository’s demonstrated approach from the improved production approach.

The raw datasets were inspected for file type and representative structure where practical. Large data should be analyzed with schema checks, row counts, sampling, and statistical summaries rather than loaded blindly into memory. Binary documents and media were checked for readability and metadata; an empty tracked `notes.docx` exists and contains no usable content.

---

## 33. How to Extend This Guide for a New Project

At the beginning of every new project, add a short project-specific section with:

```text
Project name:
Problem type:
Input unit:
Target:
Split strategy:
Baseline:
Preprocessing:
Model candidates:
Primary metric:
Secondary metrics:
Best experiment:
Known failure modes:
Deployment input contract:
Artifact locations:
Monitoring plan:
```

Then link to the relevant sections of this guide. This turns the README into a living engineering manual rather than a static collection of notes.
