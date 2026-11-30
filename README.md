# Phitron AI & Machine Learning

A structured collection of notes, notebooks, assignments, projects, datasets, and learning resources from my journey through Python, Machine Learning, Deep Learning, Advanced Deep Learning, and NLP.

## Contents

- Python programming fundamentals
- Problem-solving exercises
- NumPy and Pandas
- Data cleaning and preprocessing
- Exploratory Data Analysis and visualization
- Supervised and unsupervised Machine Learning
- Neural networks with PyTorch
- Computer vision and CNNs
- RNNs, LSTMs, and sequence models
- NLP, text preprocessing, TF-IDF, and Word2Vec
- Streamlit-based AI demos
- Assignments, examinations, and projects
- Supporting datasets, slides, PDFs, and reference documents

## Repository Structure

```text
.
├── Introduction_to_Python_and_ML/
├── Month_01_Ai_Programming_with_Python/
├── Month_02_Machine_Learning/
├── Month_03_Deep_Learning/
├── Month_04_Advance_Deep_Learning/
├── Python_Problem_Solving/
├── Project/
├── .gitignore
├── LICENSE
└── README.md
```

### Introduction to Python and ML

Introductory notebooks covering Python syntax, variables, operators, conditions, loops, strings, lists, sets, tuples, and dictionaries.

### Month 01: AI Programming with Python

Python functions, generators, file handling, exception handling, object-oriented programming, NumPy, Pandas, and data visualization.

### Month 02: Machine Learning

EDA, feature engineering, missing-value handling, outlier treatment, encoding, scaling, regression, classification, model pipelines, hyperparameter tuning, clustering, and PCA.

### Month 03: Deep Learning

Perceptrons, activation functions, gradient descent, backpropagation, PyTorch, automatic differentiation, training pipelines, datasets, DataLoaders, neural networks, GPU training, and BatchNorm.

### Month 04: Advanced Deep Learning

CNN projects, RNNs, LSTMs, sequence processing, text preprocessing, regular expressions, Bag-of-Words, TF-IDF, Word2Vec, and NLP projects.

### Projects

The `Project/` directory contains AI application demos, including Streamlit interfaces, note summarization, quiz generation, image processing, audio processing, and text-to-speech functionality.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/AlgoAbrar/Phitron_Ai_ML.git
cd Phitron_Ai_ML
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install common dependencies:

```bash
pip install numpy pandas matplotlib seaborn plotly scikit-learn jupyter notebook openpyxl pyarrow
pip install torch torchvision torchaudio
```

Some notebooks and projects may require additional packages such as NLTK, spaCy, Gensim, Streamlit, Pillow, gTTS, or an external AI API client.

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open the relevant `.ipynb` file and run the cells in order.

## Running Streamlit Projects

From the relevant project directory, run:

```bash
streamlit run app.py
```

Store API keys and private configuration in environment variables or a local `.env` file. Never commit credentials to the repository.

## Recommended Learning Order

1. Python fundamentals
2. Problem solving and file handling
3. NumPy
4. Pandas
5. Data visualization
6. Exploratory Data Analysis
7. Feature engineering and preprocessing
8. Classical Machine Learning
9. PyTorch and neural networks
10. Computer vision and CNNs
11. RNNs and LSTMs
12. NLP and text representation
13. End-to-end projects

## Notes

- Most material is organized as Jupyter notebooks for learning and experimentation.
- Some notebooks depend on local datasets or external downloads.
- Paths and package versions may need adjustment on different systems.
- Restart the notebook kernel and run cells from top to bottom when necessary.
- Large datasets and generated artifacts should not be committed unnecessarily.

## Detailed Reference Guide

A more extensive personal reference covering preprocessing, model selection, PyTorch, CNNs, RNNs, LSTMs, NLP, Transformers, debugging, and production practices is available here:

- [Detailed ML/AI/ADL/NLP Reference Guide](README_ML_AI_ADL_NLP_REFERENCE.md)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
