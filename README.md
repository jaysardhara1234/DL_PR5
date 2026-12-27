# 🎬 IMDb Movie Review Sentiment Analysis using Deep Learning

## 📌 About the Project

Movie reviews contain valuable opinions about films, but manually identifying whether thousands of reviews express positive or negative sentiment is time-consuming.

This project focuses on **Sentiment Analysis using Deep Learning**, where a model learns from the text of a movie review and predicts whether its overall sentiment is **Positive** or **Negative**.

The project uses the IMDb 50K Movie Reviews dataset and explores how different neural network architectures understand textual information, particularly the importance of word order and context.

Rather than simply training a model and checking its accuracy, this project explores the underlying working of recurrent neural networks through mathematical explanations, manual NumPy implementations, gradient-flow experiments, and practical model comparisons.

Five models are implemented and evaluated:

1. Artificial Neural Network (ANN)
2. Simple Recurrent Neural Network (SimpleRNN)
3. Long Short-Term Memory (LSTM)
4. Stacked LSTM
5. Gated Recurrent Unit (GRU)

The main objective is to understand how these architectures handle sequential information and compare their performance, computational requirements, and ability to classify movie reviews.

---

## 🎯 Problem Statement

Traditional neural networks generally process input features without explicitly maintaining information from previous time steps.

However, text is sequential. The meaning of a sentence often depends on the order of words and the context in which they appear.

Consider these examples:

| Movie Review | Sentiment |
|---|---|
| This movie was absolutely fantastic. | Positive |
| This movie was not fantastic. | Negative |
| I expected something better, but the movie was disappointing. | Negative |
| Although the beginning was slow, the movie was excellent. | Positive |

A model must understand more than individual words. It needs to learn how words relate to one another throughout a review.

This project investigates how ANN, SimpleRNN, LSTM, and GRU architectures approach this problem, and whether gated recurrent architectures offer advantages over a basic RNN.

---

## 📊 Dataset

**IMDb Dataset of 50K Movie Reviews**

The dataset contains 50,000 movie reviews labelled as positive or negative.

| Attribute | Description |
|---|---|
| Dataset | IMDb 50K Movie Reviews |
| Total Reviews | 50,000 |
| Input Feature | Review |
| Target Feature | Sentiment |
| Classification Type | Binary Classification |
| Classes | Positive, Negative |

### Download the Dataset

**[⬇️ Download IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)**

After downloading and extracting the dataset, place `IMDB Dataset.csv` in the `Dataset` folder as shown in the project structure below.

---

## ⚙️ Project Workflow

The project is divided into seven major stages. Each stage builds on the concepts and implementations developed in the previous stage.

### 1. Text Loading, Cleaning, Tokenization and Padding

Before feeding movie reviews into a neural network, the raw text must be converted into a numerical format.

The following preprocessing operations are performed:

- **Dataset inspection:** Examine the dataset structure, sample reviews, sentiment distribution, and missing values.
- **Duplicate removal:** Identify and remove duplicate reviews before splitting the data to reduce the risk of data leakage.
- **Text cleaning:** Convert text to lowercase, remove HTML tags, remove unnecessary characters, and normalize whitespace.
- **Preserving meaningful text:** Keep apostrophes and stop-words because words such as `not`, `no`, and `don't` can change the sentiment of a sentence.
- **Review length analysis:** Calculate review-length statistics and visualize the distribution of review lengths.
- **Tokenization:** Convert words into integer sequences using a vocabulary limited to 10,000 words.
- **OOV handling:** Use an Out-of-Vocabulary token to represent words outside the retained vocabulary.
- **Padding and truncation:** Make all review sequences the same length using pre-padding and pre-truncation.

The sequence length is selected using the 95th percentile of training-review lengths.

The dataset is split into:
- 80% Training data
- 20% Testing data

Stratified sampling is used to maintain the sentiment distribution across both sets. The tokenizer is fitted only on the training reviews.

**Result:** Raw movie reviews are converted into fixed-length numerical sequences that can be processed by neural network models.

### 2. RNN Intuition, ANN vs RNN and Forward Propagation

This stage establishes the fundamental concepts behind recurrent neural networks.

**ANN Baseline**

An Artificial Neural Network is implemented as a baseline using the following architecture:

`Embedding → Flatten → Dense → Sigmoid Output`

The embedding layer converts each word ID into a 32-dimensional vector. The Flatten layer converts the complete sequence into a single vector, which is passed through a dense layer for binary classification.

This baseline provides a comparison against models that explicitly process sequences.

**Understanding RNN**

A Recurrent Neural Network processes a sequence one time step at a time. It maintains a hidden state that carries information from previous time steps.

The hidden state is updated as new words are processed:

\[
h_t = \tanh(W_x x_t + W_h h_{t-1} + b)
\]

Here:
- \(x_t\): Input at the current time step.
- \(h_{t-1}\): Previous hidden state.
- \(h_t\): Current hidden state.
- \(W_x, W_h\): Trainable weight matrices.
- \(b\): Bias.

**Practical implementations and experiments:**

- Demonstrate different types of RNN architectures using input/output shapes.
- Implement RNN forward propagation manually using NumPy.
- Compare the manual implementation with Keras output.
- Understand why weight transposition is required when comparing NumPy and Keras implementations.
- Calculate the number of trainable parameters using mathematical formulas.
- Compare ANN and RNN in terms of sequential information processing.

**Result:** A theoretical and practical understanding of how recurrent networks process sequential inputs.

### 3. Types of RNN and Sentiment Classification using SimpleRNN

After understanding the basic recurrent mechanism, a SimpleRNN model is developed for actual sentiment classification.

The model architecture is:

`Input → Embedding → SimpleRNN → Dense → Sigmoid Output`

The embedding layer converts tokens into 32-dimensional vectors, while the SimpleRNN layer uses 64 hidden units to process the review sequence.

The final hidden representation is passed to a sigmoid output layer to predict the probability of positive sentiment.

**Experiments performed:**

- Demonstrate One-to-One, One-to-Many, Many-to-One, and Many-to-Many RNN structures.
- Build and train the SimpleRNN sentiment classifier.
- Plot training and validation loss.
- Plot training and validation accuracy.
- Apply Early Stopping to help prevent unnecessary training.
- Calculate trainable parameters and verify them mathematically.
- Evaluate predictions using accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Understand the role of the Embedding layer in converting words into dense vector representations.

**Result:** A working recurrent neural network that classifies movie reviews based on their sequential text representation.

### 4. Backpropagation Through Time and Problems with RNN

A major challenge in training recurrent neural networks is that gradients must propagate through multiple time steps.

This stage investigates how gradients behave during recurrent training and why long sequences can make learning difficult.

**Concepts covered:**

- Backpropagation Through Time (BPTT).
- Vanishing gradient problem.
- Exploding gradient problem.
- Effect of sequence length on gradient propagation.

**Experiments performed:**

1. **Gradient-flow analysis:** Use TensorFlow GradientTape to examine gradient magnitudes across input time positions.
2. **Sequence-length experiment:** Train separate SimpleRNN models with sequence lengths of 50, 100, 200, and 300, then compare their test accuracy.
3. **Exploding-gradient demonstration:** Train a SimpleRNN using a deliberately large learning rate and observe the training loss.
4. **Gradient clipping:** Retrain using gradient clipping (`clipnorm=1.0`) and compare the loss curves.

**Result:** Practical investigation of gradient-related problems in recurrent networks and the effect of gradient clipping on training stability.

### 5. Long Short-Term Memory (LSTM)

SimpleRNN can struggle to preserve information across long sequences because gradients may diminish during backpropagation.

Long Short-Term Memory networks introduce a cell state and gating mechanisms to control how information is retained, updated, and forgotten.

The three main gates are:

- **Forget Gate:** Controls which existing information should be discarded.
- **Input Gate:** Controls which new information should be stored.
- **Output Gate:** Controls which information is used to produce the hidden output.

**Experiments and implementations:**

- Understand LSTM architecture and its mathematical equations.
- Study how the cell state helps preserve information over longer sequences.
- Calculate LSTM trainable parameters using mathematical formulas.
- Implement a single LSTM forward-propagation step manually using NumPy.
- Build, train, and evaluate an LSTM sentiment classifier.
- Compare gradient flow between SimpleRNN and LSTM.
- Build a Stacked LSTM architecture using two LSTM layers.

The Stacked LSTM architecture is:

`Input → Embedding → LSTM(64, return_sequences=True) → LSTM(32) → Dense → Sigmoid Output`

The first LSTM returns the complete sequence of hidden states so that the second LSTM can process them.

**Result:** Understand how LSTM uses gates and cell-state information to address limitations associated with basic recurrent networks.

### 6. Gated Recurrent Unit (GRU)

GRU is another gated recurrent architecture designed to capture sequential dependencies with a comparatively simpler gating structure than LSTM.

It uses two main gates:

- **Update Gate:** Controls how much previous information is retained and how much new information is incorporated.
- **Reset Gate:** Controls how much previous hidden-state information contributes to the candidate state.

**Experiments performed:**

- Understand GRU architecture and its mathematical equations.
- Study the update and reset gates.
- Compare GRU and LSTM architectures.
- Calculate GRU trainable parameters mathematically and verify them using Keras.
- Build, train, and evaluate a GRU sentiment classifier.
- Compare gradient flow among SimpleRNN, LSTM, and GRU.
- Experiment with different hidden-unit sizes: 32, 64, and 128.
- Compare the effect of hidden-unit size on model accuracy and parameter count.

**Result:** Understand the GRU architecture and evaluate how its gating mechanism and model size affect sentiment classification.

### 7. Final Model Comparison, Error Analysis and Inference

The final stage brings together the trained models and evaluates their performance.

**Models compared:**

| Model | Architecture |
|---|---|
| ANN Baseline | Embedding → Flatten → Dense |
| SimpleRNN | Embedding → SimpleRNN(64) → Dense |
| LSTM | Embedding → LSTM(64) → Dense |
| Stacked LSTM | Embedding → LSTM(64) → LSTM(32) → Dense |
| GRU | Embedding → GRU(64) → Dense |

**A. Full Model Comparison**

All five models are compared using:

- Test accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Trainable parameter count
- Average training time per epoch
- Number of epochs trained

The results are displayed in a comparison table, with the highest value highlighted for the predictive metrics.

**B. ROC Curve Comparison**

ROC curves are plotted to compare the classification performance of ANN, SimpleRNN, LSTM, and GRU using their predicted probabilities.

The Area Under the Curve (AUC) helps evaluate how well each model distinguishes between positive and negative reviews.

**C. Sequence-Length Analysis**

The best-performing model between LSTM and GRU, based on test accuracy, is selected and compared against SimpleRNN.

Test reviews are divided into three groups:

- Short reviews: Fewer than 100 words.
- Medium reviews: 100–250 words.
- Long reviews: More than 250 words.

The accuracy of both models is calculated separately for each group.

This experiment helps examine how model performance changes with review length.

**D. Error Analysis**

The selected LSTM or GRU model is used to inspect incorrect predictions.

The notebook displays:
- Up to four False Positives.
- Up to four False Negatives.
- Actual sentiment labels.
- Predicted sentiment labels.
- Predicted probabilities.
- Cleaned review text.

This makes it possible to investigate difficult cases involving negation, sarcasm, mixed opinions, long reviews, and context-dependent sentiment.

**E. Sentiment Prediction on New Text**

A reusable `predict_sentiment(text)` function is created.

It applies the same preprocessing steps used during training:

1. Clean the input text.
2. Convert it into a token sequence.
3. Apply the trained tokenizer.
4. Pad or truncate the sequence to `MAXLEN`.
5. Pass it to the selected model.
6. Return the predicted sentiment and positive-class probability.

The function is tested using different sentences, including positive, negative, negation, double-negation, sarcastic, and short examples.

**Result:** A complete model comparison and an inference function that can classify previously unseen movie-review text.

---

## 🧰 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Building and training deep learning models |
| NumPy | Manual mathematical implementations and numerical operations |
| Pandas | Dataset processing and result analysis |
| Matplotlib | Visualizations and performance plots |
| Scikit-learn | Dataset splitting and evaluation metrics |
| Jupyter Notebook | Development and experimentation environment |

---

## 📁 Repository Structure

```text
DL_PR5/
│
├── Dataset/
│   └── IMDB Dataset.csv
│
├── Notebook/
│   ├── DL_PR5.ipynb
│   └── plots/
│       ├── full_model_results.csv
│       └── full_model_results.html
│
└── README.md
```

**Dataset note:** The CSV file is not committed to GitHub because it exceeds the regular 25 MB file-upload limit. Download it using the Kaggle link above and place it in the `Dataset` folder.

The notebook reads the dataset using:

```python
pd.read_csv('../Dataset/IMDB Dataset.csv')
```

Therefore, keep the notebook inside the `Notebook` folder and the dataset folder at the project root.

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd DL_PR5
```

### 2. Download the dataset

Download the IMDb dataset from:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Extract the downloaded file and place `IMDB Dataset.csv` inside:

```text
DL_PR5/Dataset/
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow jupyter
```

### 4. Open Jupyter Notebook

```bash
cd Notebook
jupyter notebook DL_PR5.ipynb
```

### 5. Run the notebook

Execute the cells sequentially, starting from the library imports and dataset loading.

The notebook will perform preprocessing, train the models, run the experiments, display evaluation results, and generate the final comparison files.

---

## 📈 Output and Generated Files

After successful execution, the notebook generates the following comparison files:

| File | Description |
|---|---|
| `full_model_results.csv` | Numerical performance comparison of all five models. |
| `full_model_results.html` | Formatted HTML version of the model comparison table. |

It also displays training curves, accuracy comparisons, confusion matrices, ROC curves, gradient-flow plots, review-length analysis, and inference results throughout the notebook.

---

## 🧠 What This Project Demonstrates

This project demonstrates practical understanding of:

- Natural Language Processing and text preprocessing.
- Word embeddings and numerical sequence representation.
- ANN and recurrent neural network architectures.
- Manual RNN and LSTM forward propagation using NumPy.
- Mathematical calculation and verification of trainable parameters.
- Backpropagation Through Time.
- Vanishing and exploding gradient problems.
- Gradient analysis using TensorFlow GradientTape.
- Gradient clipping and training stability.
- LSTM and GRU gating mechanisms.
- Stacked recurrent architectures.
- Model evaluation and comparative analysis.
- Error analysis and prediction on unseen text.

---

## 🏁 Final Objective

The objective of this project is not just to achieve sentiment classification, but to understand **how different deep learning architectures learn from sequential text**.

By implementing ANN, SimpleRNN, LSTM, Stacked LSTM, and GRU, and performing mathematical, gradient-flow, sequence-length, and performance experiments, this project provides an end-to-end practical study of recurrent neural networks for sentiment analysis.
