# 🔢 Handwritten Digit Recognition Using CNN

A deep learning project that recognizes handwritten digits (0–9) using a **Convolutional Neural Network (CNN)** trained on the MNIST dataset.

The project achieves **99.26% test accuracy** and includes an interactive Streamlit application where users can draw digits and receive predictions with confidence scores and probability distributions.

## ✨ Features

- MNIST dataset exploration and visualization.
- Image normalization and preprocessing.
- CNN architecture built using TensorFlow and Keras.
- Model training with validation monitoring.
- Performance evaluation using accuracy, precision, recall and F1-score.
- Confusion matrix and misclassification analysis.
- Interactive handwritten digit drawing canvas.
- Real-time digit prediction.
- Prediction confidence and class probability visualization.
- Clear canvas functionality.

## 🖥️ Application Preview

![Handwritten Digit Recognition Application](screenshots/app-preview.png)

## 🧠 CNN Architecture

The model uses two convolutional blocks followed by fully connected layers.

| Layer | Configuration |
|---|---|
| Input | 28 × 28 × 1 |
| Conv2D | 32 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Conv2D | 64 filters, 3 × 3, ReLU |
| MaxPooling2D | 2 × 2 |
| Flatten | Feature vector |
| Dense | 128 neurons, ReLU |
| Dropout | 0.5 |
| Output | 10 neurons, Softmax |

**Optimizer:** Adam  
**Loss Function:** Sparse Categorical Crossentropy  
**Epochs:** 10  
**Batch Size:** 64

## 📊 Model Performance

The model was evaluated on the independent MNIST test dataset containing 10,000 images.

| Metric | Result |
|---|---:|
| Training Accuracy | 99.24% |
| Validation Accuracy | 99.13% |
| Test Accuracy | **99.26%** |
| Test Loss | 0.0248 |

### Evaluation Techniques

- Confusion Matrix
- Classification Report
- Precision, Recall and F1-score
- Training and Validation Learning Curves
- Misclassification Analysis

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Deep Learning | TensorFlow, Keras |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-learn |
| Image Processing | Pillow |
| Web Application | Streamlit |
| Drawing Canvas | Streamlit Drawable Canvas |
| Version Control | Git, GitHub |

## 📁 Project Structure

```text
handwritten-digit-recognition/
│
├── notebooks/
│   └── mnist_cnn.ipynb
│
├── models/
│   └── digit_classifier.keras
│
├── src/
│   ├── __init__.py
│   └── predict.py
│
├── screenshots/
│   └── app-preview.png
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/ChetanDixit-0717/handwritten-digit-recognition.git

cd handwritten-digit-recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 🎯 How to Use

1. Open the application.
2. Draw a handwritten digit between 0 and 9.
3. Click **Predict**.
4. View the predicted digit and confidence score.
5. Explore the probability distribution across all ten classes.
6. Click **Clear** to start another prediction.

## 🔍 Error Analysis

A confusion matrix was used to identify frequently confused digit pairs.

Misclassified images were visualized to investigate handwriting ambiguity and understand the model's classification errors.

## 🚀 Future Improvements

- Improve generalization to diverse handwriting styles.
- Support uploaded handwritten digit images.
- Experiment with data augmentation.
- Deploy the application publicly.
- Explore model optimization techniques.

## 👨‍💻 Author

**Chetan Dixit**

B.Tech Computer Science and Engineering (AI & ML)

- [GitHub](https://github.com/ChetanDixit-0717)
- [LeetCode](https://leetcode.com/u/Chetan0717/)