# 💳 Data Balancing with Gen AI for Credit Card Fraud Detection

## 📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using Deep Learning combined with Generative AI-based data balancing techniques.

Due to the highly imbalanced nature of fraud datasets, Generative AI is used to balance the minority class before training a classification model.

---

# 🧠 Model Architecture Overview

The system consists of two main components:

1️⃣ **Generator Model (Sequential_33)**
2️⃣ **Fraud Detection Classifier (Sequential_34)**

These are combined into a final composite model (`model_7`).

---

# 📥 Input Description

### 🔹 Input Shape:

```
(None, 29)
```

### 🔹 Meaning:

* Each transaction contains **29 numerical features**
* These are PCA-transformed features (V1 to V28 + Amount)
* `None` represents variable batch size

### 🔹 Input Data Type:

* Scaled numerical transaction data
* Preprocessed using normalization (e.g., StandardScaler)

---

# 📤 Output Description

### 🔹 Output Shape:

```
(None, 1)
```

### 🔹 Meaning:

* Single neuron output
* Binary classification

### 🔹 Output Interpretation:

| Output Value | Meaning                |
| ------------ | ---------------------- |
| 0            | Legitimate Transaction |
| 1            | Fraudulent Transaction |

The output layer uses **Sigmoid activation**, producing probability values between 0 and 1.

---

# 🔎 Detailed Model Breakdown

## 🔹 Classifier Model (Sequential_34)

| Layer | Type        | Output Shape | Parameters |
| ----- | ----------- | ------------ | ---------- |
| Dense | 128 neurons | (None, 128)  | 3,840      |
| Dense | 64 neurons  | (None, 64)   | 8,256      |
| Dense | 32 neurons  | (None, 32)   | 2,080      |
| Dense | 32 neurons  | (None, 32)   | 1,056      |
| Dense | 16 neurons  | (None, 16)   | 528        |
| Dense | 1 neuron    | (None, 1)    | 17         |

### Total Parameters:

15,777 trainable parameters

This is the **fraud classification neural network**.

---

## 🔹 Combined Model (model_7)

| Component                  | Output Shape | Parameters |
| -------------------------- | ------------ | ---------- |
| Input Layer                | (None, 29)   | 0          |
| Generator (Sequential_33)  | (None, 29)   | 16,029     |
| Classifier (Sequential_34) | (None, 1)    | 15,777     |

### Total Parameters:

31,806

* Trainable: 15,581
* Non-trainable: 16,225

The generator helps balance fraud data, while the classifier performs final prediction.

---

# ⚙️ Training Configuration

* Loss Function: Binary Crossentropy
* Optimizer: Adam
* Output Activation: Sigmoid
* Problem Type: Binary Classification

---

# 📊 Data Flow Summary

Transaction Data (29 Features)
⬇
Generator (Data Balancing via Gen AI)
⬇
Fraud Detection Neural Network
⬇
Fraud Probability (0 or 1)

---

# 🎯 Objective

* Handle class imbalance using Generative AI
* Improve fraud detection accuracy
* Reduce false negatives (missed fraud cases)

---

# 🚀 How to Run

1. Install dependencies:

   ```
   pip install numpy pandas tensorflow scikit-learn matplotlib seaborn
   ```

2. Place dataset in project directory.

3. Run the notebook:

   ```
   jupyter notebook
   ```
