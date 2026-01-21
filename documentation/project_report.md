# Computational Intelligence Project Report

## Deep Learning Approaches to Medical Image Classification and Sentiment Analysis

**Student Name:** [Your Name]  
**Student ID:** [Your ID]  
**Module:** Computational Intelligence  
**Date:** January 2026

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Task 1: Medical Image Classification](#2-task-1-medical-image-classification)
   - 2.1 Dataset Description and Metadata
   - 2.2 Data Preprocessing and Augmentation
   - 2.3 Neural Network Architectures
   - 2.4 Hyperparameters and Training Configuration
   - 2.5 Results and Evaluation
   - 2.6 Interpretation and Discussion
3. [Task 2: Sentiment Analysis](#3-task-2-sentiment-analysis)
   - 3.1 Dataset Description and Metadata
   - 3.2 Text Preprocessing and Feature Extraction
   - 3.3 Neural Network Architectures
   - 3.4 Hyperparameters and Training Configuration
   - 3.5 Results and Evaluation
   - 3.6 Interpretation and Discussion
4. [Conclusion and Reflection](#4-conclusion-and-reflection)
5. [References](#5-references)

---

## 1. Introduction

This project investigates the application of deep learning neural networks to two distinct classification problems: medical image classification for pneumonia detection and sentiment analysis of movie reviews. Deep learning has fundamentally transformed machine learning by enabling automatic feature extraction from raw data, eliminating the need for hand-crafted feature engineering (LeCun et al., 2015). The hierarchical representation learning capability of neural networks makes them particularly suited to complex pattern recognition tasks in both computer vision and natural language processing domains (Goodfellow et al., 2016).

For each task, two neural network architectures with fundamentally different structural approaches are designed, trained, and evaluated:

**Medical Image Classification:**

- Convolutional Neural Network (CNN) with Batch Normalization
- Vision Transformer (ViT) with Self-Attention Mechanism

**Sentiment Analysis:**

- Bidirectional Long Short-Term Memory (LSTM) Network
- Transformer Encoder with Multi-Head Self-Attention

The selection of these architectures allows for meaningful comparison between traditional approaches (CNNs for images, LSTMs for sequences) and modern attention-based Transformer architectures that have achieved state-of-the-art results across multiple domains (Vaswani et al., 2017; Dosovitskiy et al., 2021).

### Project Objectives

1. Prepare and preprocess datasets appropriate for deep learning applications
2. Design and implement multiple neural network architectures with different structural approaches
3. Train models using proper validation strategies to prevent overfitting
4. Evaluate and compare model performance using appropriate metrics
5. Gain practical insights into the effectiveness of different neural network designs

---

## 2. Task 1: Medical Image Classification

### 2.1 Dataset Description and Metadata

**Dataset:** Chest X-Ray Images (Pneumonia Detection)  
**Source:** Kaggle - Paul Mooney's Chest X-Ray dataset (Mooney, 2018)

| Attribute | Details |
| --------- | ------- |
| Total Images | 5,856 chest X-ray images |
| Classes | NORMAL (healthy) and PNEUMONIA (infected) |
| Format | JPEG, variable dimensions |
| Original Split | Train: 5,216 / Validation: 16 / Test: 624 |
| Applied Split | Train: 4,434 / Validation: 782 / Test: 624 |

**Class Distribution Analysis:**

The dataset exhibits significant class imbalance with a Pneumonia-to-Normal ratio of approximately 3:1 in the training set. This reflects real-world clinical distributions where pneumonia cases often outnumber normal X-rays in hospital datasets (Rajpurkar et al., 2017). The imbalanced nature of medical imaging datasets is a well-documented challenge that can bias models toward the majority class (Johnson & Khoshgoftaar, 2019).

![Class Distribution](../results/medical_images/class_distribution.png)

*Figure 1: Class distribution showing the imbalance between Normal and Pneumonia cases across dataset splits.*

**Clinical Relevance:**

Pneumonia remains a leading cause of death worldwide, particularly among children under five and adults over 65 (World Health Organization, 2021). Automated detection from chest X-rays has the potential to assist radiologists in high-volume settings, reduce diagnostic time, and enable screening in resource-limited areas where specialist radiologists are unavailable (Kermany et al., 2018).

**Image Properties:**

Analysis of image dimensions revealed considerable variation in the original images, with widths ranging from approximately 400 to 2500 pixels. Pixel intensity distributions showed subtle differences between classes, with pneumonia X-rays exhibiting slightly lower mean intensities due to the presence of pulmonary infiltrates that appear as opaque regions on X-rays.

![Image Properties](../results/medical_images/image_properties_analysis.png)

*Figure 2: Analysis of image dimensions and pixel intensity distributions across classes.*

### 2.2 Data Preprocessing and Augmentation

Preprocessing medical images requires standardization to ensure consistent input dimensions while preserving diagnostic information (Litjens et al., 2017). The following preprocessing pipeline was implemented:

| Step | Implementation | Rationale |
| ---- | -------------- | --------- |
| Resize | 224×224 pixels | Standard input size for CNN architectures; balances resolution and computational cost |
| Grayscale to RGB | 3-channel conversion | Enables compatibility with architectures pre-trained on RGB images |
| Normalization | ImageNet mean/std (μ=[0.485, 0.456, 0.406], σ=[0.229, 0.224, 0.225]) | Accelerates convergence and provides numerical stability (Ioffe & Szegedy, 2015) |

**Data Augmentation Strategy:**

Data augmentation artificially expands the training set by applying transformations that preserve the diagnostic content while introducing variations the model may encounter in practice (Shorten & Khoshgoftaar, 2019). The following augmentations were applied during training:

| Augmentation | Parameter | Clinical Justification |
| ------------ | --------- | ---------------------- |
| Horizontal Flip | 50% probability | X-rays can be viewed from either orientation without affecting diagnosis |
| Rotation | ±15 degrees | Accounts for patient positioning variations during imaging |
| Brightness/Contrast | ±20% variation | Simulates different X-ray machine settings and exposure levels |
| Affine Translation | ±10% | Accounts for centering variations in patient positioning |

![Augmentation Demo](../results/medical_images/augmentation_demo.png)

*Figure 3: Demonstration of data augmentation transformations applied to a single X-ray image.*

**Data Split Strategy:**

The original validation set contained only 16 images, which is insufficient for reliable validation. Therefore, the training set was re-split using an 85/15 ratio to create a proper validation set:

| Set | Size | Purpose |
| --- | ---- | ------- |
| Training | 4,434 images (85%) | Model weight optimization through backpropagation |
| Validation | 782 images (15%) | Hyperparameter tuning and early stopping decisions |
| Test | 624 images | Final unbiased performance evaluation |

![Dataset Split](../results/medical_images/dataset_split.png)

*Figure 4: Distribution of images across training, validation, and test sets.*

### 2.3 Neural Network Architectures

#### Model 1: Convolutional Neural Network (CNN) with Batch Normalization

The first architecture is a VGG-style CNN (Simonyan & Zisserman, 2015) incorporating modern improvements including Batch Normalization and Global Average Pooling. CNNs leverage the spatial hierarchy of images through local receptive fields and weight sharing, making them highly effective for image classification tasks (Krizhevsky et al., 2012).

**Architecture Design:**

| Layer Block | Components | Output Shape | Function |
| ----------- | ---------- | ------------ | -------- |
| Input | - | 224×224×3 | RGB image input |
| Block 1 | Conv2d(32), BatchNorm, ReLU, MaxPool, Dropout | 112×112×32 | Edge and texture detection |
| Block 2 | Conv2d(64), BatchNorm, ReLU, MaxPool, Dropout | 56×56×64 | Pattern composition |
| Block 3 | Conv2d(128), BatchNorm, ReLU, MaxPool, Dropout | 28×28×128 | High-level feature extraction |
| Block 4 | Conv2d(128), BatchNorm, ReLU, GlobalAvgPool | 1×1×128 | Spatial aggregation |
| Classifier | Dense(64), ReLU, Dropout(0.5), Dense(1), Sigmoid | 1 | Binary probability output |

**Total Parameters:** 249,857

**Key Architectural Decisions:**

1. **Batch Normalization:** Inserted after each convolutional layer to normalize activations, enabling higher learning rates and faster convergence while acting as a regularizer (Ioffe & Szegedy, 2015).

2. **Global Average Pooling:** Replaces traditional fully connected layers, reducing parameters and providing translation invariance (Lin et al., 2014).

3. **Dropout (0.25 spatial, 0.5 dense):** Applied as regularization to prevent overfitting, forcing the network to learn distributed representations (Srivastava et al., 2014).

4. **ReLU Activation:** f(x) = max(0, x) - Computationally efficient and addresses the vanishing gradient problem (Nair & Hinton, 2010).

#### Model 2: Vision Transformer (ViT) with Self-Attention

The Vision Transformer adapts the Transformer architecture, originally designed for natural language processing, to image classification by treating images as sequences of patches (Dosovitskiy et al., 2021). This approach enables the model to capture global relationships from the first layer.

**Patch Embedding Process:**

Images are divided into non-overlapping patches (32×32 pixels), resulting in 49 patches per image (7×7 grid). Each patch is linearly projected to an embedding dimension of 128, and a learnable [CLS] classification token is prepended to the sequence.

**Self-Attention Mechanism:**

The core innovation is multi-head self-attention, computed as:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where Q (Query), K (Key), and V (Value) are linear projections of the input. This allows each patch to attend to all other patches, capturing global spatial relationships (Vaswani et al., 2017).

**Architecture Configuration:**

| Component | Configuration | Description |
| --------- | ------------- | ----------- |
| Patch Size | 32×32 | Balance between sequence length and patch resolution |
| Embedding Dimension | 128 | Representation capacity per token |
| Transformer Depth | 4 layers | Sequential self-attention blocks |
| Attention Heads | 4 | Parallel attention patterns |
| MLP Ratio | 2.0 | Feed-forward hidden dimension expansion |
| Classification Head | Dense(64), ReLU, Dense(1), Sigmoid | Binary output |

**Total Parameters:** 938,369

**Architectural Comparison:**

| Feature | CNN | Vision Transformer |
| ------- | --- | ------------------ |
| Receptive Field | Local → Global (gradual expansion) | Global from first layer |
| Inductive Bias | Translation equivariance built-in | Must be learned from data |
| Interpretability | Feature maps (indirect) | Attention maps (explicit) |
| Parameter Efficiency | Lower parameter count | Higher parameter count |
| Data Requirements | Works well with smaller datasets | Benefits from larger datasets |

### 2.4 Hyperparameters and Training Configuration

The selection of hyperparameters significantly impacts model convergence and final performance (Bengio, 2012). The following configurations were used:

| Hyperparameter | CNN | Vision Transformer | Justification |
| -------------- | --- | ------------------ | ------------- |
| Learning Rate | 0.001 | 0.0005 | ViT benefits from smaller LR for stable training (Dosovitskiy et al., 2021) |
| Optimizer | Adam (β₁=0.9, β₂=0.999) | Adam | Adaptive learning rates, robust default choice (Kingma & Ba, 2015) |
| Batch Size | 32 | 32 | Balance between gradient stability and memory usage |
| Max Epochs | 10 | 10 | Sufficient for convergence with early stopping |
| Early Stopping Patience | 3 epochs | 3 epochs | Prevents overfitting when validation loss plateaus |

**Loss Function: Binary Cross-Entropy**

For binary classification (Normal vs Pneumonia), Binary Cross-Entropy (BCE) loss is employed:

$$\mathcal{L}_{BCE} = -\frac{1}{N}\sum_{i=1}^{N}[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

BCE heavily penalizes confident incorrect predictions, encouraging well-calibrated probability outputs (Murphy, 2012).

**Activation Functions:**

| Function | Location | Purpose |
| -------- | -------- | ------- |
| ReLU | CNN hidden layers | Computationally efficient, mitigates vanishing gradients |
| GELU | ViT feed-forward | Smoother activation, empirically better for Transformers (Hendrycks & Gimpel, 2016) |
| Sigmoid | Output layer | Maps logits to probability [0, 1] |

### 2.5 Results and Evaluation

Both models were trained and evaluated on the held-out test set to obtain unbiased performance estimates.

**Test Set Performance:**

| Model | Test Accuracy | Test Loss | AUC-ROC | Epochs Trained |
| ----- | ------------- | --------- | ------- | -------------- |
| CNN | 73.72% | 0.5717 | 0.9138 | 10 |
| Vision Transformer | 74.52% | 0.6088 | 0.8856 | 9 |

![Training History](../results/medical_images/training_history_comparison.png)

*Figure 5: Training and validation accuracy/loss curves over epochs for both models.*

**Confusion Matrix Analysis:**

![Confusion Matrices](../results/medical_images/confusion_matrices.png)

*Figure 6: Confusion matrices showing classification performance for CNN and Vision Transformer.*

The confusion matrices reveal the distribution of correct and incorrect predictions:

- **True Negatives (TN):** Normal cases correctly identified
- **False Positives (FP):** Normal cases incorrectly classified as Pneumonia
- **False Negatives (FN):** Pneumonia cases missed (critical in medical context)
- **True Positives (TP):** Pneumonia cases correctly detected

**ROC and Precision-Recall Analysis:**

![ROC Curves](../results/medical_images/roc_pr_curves.png)

*Figure 7: ROC curves and Precision-Recall curves comparing model discrimination ability.*

The Area Under the Curve (AUC-ROC) provides a threshold-independent measure of discriminative ability. The CNN achieved AUC = 0.914, outperforming the ViT (AUC = 0.886) on this metric, suggesting better probability calibration.

![Model Comparison](../results/medical_images/model_comparison_metrics.png)

*Figure 8: Comprehensive comparison of evaluation metrics across both models.*

### 2.6 Interpretation and Discussion

**Performance Analysis:**

Both models achieved comparable test accuracy (~74%), which is reasonable given the dataset size and class imbalance. The CNN slightly outperformed the Vision Transformer in AUC-ROC (0.914 vs 0.886), suggesting better probability calibration. This aligns with research indicating that Vision Transformers typically require larger datasets to fully leverage their capacity (Dosovitskiy et al., 2021).

**Clinical Significance:**

In medical diagnosis, recall (sensitivity) is particularly critical—missing a pneumonia case (false negative) has more severe consequences than a false alarm. Both models demonstrated high recall for the pneumonia class, which is desirable in a screening context where false negatives should be minimized (Rajpurkar et al., 2017).

**Architectural Insights:**

The Vision Transformer's attention mechanism provides interpretability by visualizing which image regions influence predictions. This transparency is valuable for clinical applications where understanding model reasoning is important for physician trust and regulatory compliance (Holzinger et al., 2019).

**Overfitting Considerations:**

The training curves show some gap between training and validation performance, indicating mild overfitting. Early stopping successfully prevented severe overfitting by halting training when validation performance plateaued. Additional regularization techniques such as data augmentation and dropout proved essential for generalization.

---

## 3. Task 2: Sentiment Analysis

### 3.1 Dataset Description and Metadata

**Dataset:** IMDb Movie Reviews  
**Source:** Kaggle - IMDb Dataset of 50K Movie Reviews (Maas et al., 2011)

| Attribute | Details |
| --------- | ------- |
| Total Reviews | 50,000 movie reviews |
| Classes | Positive and Negative sentiment |
| Balance | Perfectly balanced (25,000 each class) |
| Language | English |
| Content Type | Full-length movie reviews with HTML artifacts |

**Class Distribution:**

Unlike the medical imaging dataset, the IMDb dataset is perfectly balanced with 50% positive and 50% negative reviews. This eliminates class imbalance as a confounding factor and simplifies the learning task (He & Garcia, 2009).

![Sentiment Distribution](../results/sentiment_analysis/class_distribution.png)

*Figure 9: Perfect class balance in the IMDb sentiment dataset.*

**Review Length Analysis:**

Review length varies considerably, with an average of approximately 230 words and a range from very short comments to multi-paragraph analyses. The distribution is right-skewed, with most reviews containing 100-400 words.

![Review Length](../results/sentiment_analysis/review_length_analysis.png)

*Figure 10: Distribution of review lengths across positive and negative sentiments.*

The similar length distributions between positive and negative reviews indicate that review length is not a discriminative feature for sentiment classification, requiring models to learn semantic content rather than superficial statistics.

### 3.2 Text Preprocessing and Feature Extraction

Natural language processing requires transforming raw text into numerical representations suitable for neural networks (Goldberg, 2017). The following preprocessing pipeline was implemented:

| Step | Implementation | Purpose |
| ---- | -------------- | ------- |
| HTML Removal | Regex: `<[^>]+>` | Remove web artifacts (e.g., `<br>`, `&amp;`) |
| Special Character Removal | Keep only `[a-zA-Z\s]` | Remove punctuation, digits, and noise |
| Lowercase Conversion | `.lower()` | Normalize text ("Great" = "great") |
| Tokenization | Whitespace splitting | Convert to word list |
| Vocabulary Building | Top 10,000 words | Balance coverage and model complexity |
| Sequence Padding | Max length = 200 | Fixed-length input requirement |
| Integer Encoding | Word → Index mapping | Neural network compatible format |

**Vocabulary Construction:**

A vocabulary was built from the most frequent 10,000 words in the training corpus, with two special tokens:

- `<PAD>` (index 0): Padding token for shorter sequences
- `<UNK>` (index 1): Unknown token for out-of-vocabulary words

Analysis showed that the top 10,000 words cover approximately 95% of all text, providing an effective balance between coverage and model complexity (Mikolov et al., 2013).

![Vocabulary Analysis](../results/sentiment_analysis/vocabulary_analysis.png)

*Figure 11: Most common words and vocabulary coverage analysis.*

**Sequence Length Selection:**

A maximum sequence length of 200 tokens was selected based on analysis of the review length distribution. This captures the majority of review content while maintaining computational efficiency. Reviews longer than 200 tokens are truncated, and shorter reviews are padded with zeros.

### 3.3 Neural Network Architectures

#### Model 1: Bidirectional LSTM Network

Long Short-Term Memory (LSTM) networks are a variant of Recurrent Neural Networks (RNNs) designed to capture long-range dependencies in sequential data by introducing gating mechanisms that control information flow (Hochreiter & Schmidhuber, 1997).

**LSTM Cell Equations:**

The LSTM cell uses three gates to regulate information:

**Forget Gate:** $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$

**Input Gate:** $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$

**Output Gate:** $o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$

**Cell State Update:** $C_t = f_t \odot C_{t-1} + i_t \odot \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$

**Architecture Configuration:**

| Layer | Configuration | Output Shape | Function |
| ----- | ------------- | ------------ | -------- |
| Embedding | 10,000 vocab × 128 dim | (batch, 200, 128) | Dense word representations |
| Bidirectional LSTM | 128 hidden, 2 layers | (batch, 200, 256) | Sequential context encoding |
| Hidden Concatenation | Forward + Backward | (batch, 256) | Combined directional context |
| Dropout | 0.5 probability | (batch, 256) | Regularization |
| Dense + Sigmoid | 256 → 1 | (batch, 1) | Binary probability |

**Total Parameters:** 1,939,713

**Bidirectional Processing:**

The bidirectional architecture processes sequences in both forward and backward directions, concatenating the final hidden states. This captures context from both preceding and following words, which is particularly important for understanding negation and complex sentence structures (Schuster & Paliwal, 1997).

#### Model 2: Transformer Encoder with Self-Attention

The Transformer architecture processes all tokens in parallel using self-attention, eliminating the sequential bottleneck of RNNs and enabling more effective capture of long-range dependencies (Vaswani et al., 2017).

**Self-Attention Mechanism:**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Multi-head attention extends this by running multiple attention operations in parallel:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O$$

where each head learns different aspects of word relationships.

**Positional Encoding:**

Since Transformers lack inherent sequence order, sinusoidal positional encodings are added to embeddings:

$$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{model}})$$

$$PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{model}})$$

**Architecture Configuration:**

| Layer | Configuration | Output Shape | Function |
| ----- | ------------- | ------------ | -------- |
| Embedding | 10,000 vocab × 128 dim | (batch, 200, 128) | Word representations |
| Positional Encoding | Sinusoidal | (batch, 200, 128) | Position information |
| Transformer Blocks ×4 | 4 heads, 128 dim | (batch, 200, 128) | Self-attention layers |
| Global Average Pool | Over sequence | (batch, 128) | Aggregate representations |
| Dense + Sigmoid | 128 → 1 | (batch, 1) | Binary probability |

**Total Parameters:** 2,081,665

**Architectural Comparison:**

| Feature | LSTM | Transformer |
| ------- | ---- | ----------- |
| Processing | Sequential (word by word) | Parallel (all at once) |
| Long-range Context | Hidden state can decay | Equal access to all positions |
| Training Speed | Slower (sequential dependency) | Faster (parallelizable) |
| Attention | Implicit in hidden state | Explicit attention weights |
| Interpretability | Limited | Attention visualization |

### 3.4 Hyperparameters and Training Configuration

| Hyperparameter | LSTM | Transformer | Justification |
| -------------- | ---- | ----------- | ------------- |
| Learning Rate | 0.001 | 0.0001 | Transformers need smaller LR for stability (Vaswani et al., 2017) |
| Optimizer | Adam | Adam | Adaptive learning rates |
| Batch Size | 64 | 64 | Appropriate for text sequences |
| Max Epochs | 15 | 15 | With early stopping |
| Embedding Dimension | 128 | 128 | Rich semantic representations |
| Hidden/Model Dimension | 128 | 128 | Consistent capacity comparison |
| Dropout | 0.5 | 0.1 | LSTMs typically require more regularization |
| Early Stopping Patience | 3 | 3 | Prevents overfitting |

**Data Split:**

| Set | Size | Percentage | Purpose |
| --- | ---- | ---------- | ------- |
| Training | 32,000 | 64% | Model learning |
| Validation | 8,000 | 16% | Hyperparameter tuning |
| Test | 10,000 | 20% | Final evaluation |

![Dataset Split](../results/sentiment_analysis/dataset_split.png)

*Figure 12: Distribution of reviews across training, validation, and test sets.*

### 3.5 Results and Evaluation

**Test Set Performance:**

| Model | Test Accuracy | Test Loss | AUC-ROC | Epochs Trained |
| ----- | ------------- | --------- | ------- | -------------- |
| LSTM | 87.04% | 0.3234 | 0.9422 | 11 |
| Transformer | 84.85% | 0.3506 | 0.9261 | 11 |

![Training History](../results/sentiment_analysis/training_history_comparison.png)

*Figure 13: Training and validation performance curves for LSTM and Transformer models.*

**Confusion Matrix Analysis:**

![Confusion Matrices](../results/sentiment_analysis/confusion_matrices.png)

*Figure 14: Confusion matrices showing classification performance for both sentiment models.*

Both models demonstrate balanced performance across classes, with similar error patterns for positive and negative sentiments.

**ROC and Metrics Comparison:**

![Model Comparison](../results/sentiment_analysis/model_comparison.png)

*Figure 15: ROC curves and comprehensive metrics comparison for sentiment models.*

**Attention Visualization:**

The Transformer's attention mechanism enables visualization of which words influence predictions:

![Attention Visualization](../results/sentiment_analysis/attention_visualization.png)

*Figure 16: Attention weights showing which words the Transformer focuses on for sentiment prediction.*

### 3.6 Interpretation and Discussion

**Performance Analysis:**

The LSTM achieved higher test accuracy (87.04%) compared to the Transformer (84.85%), along with better AUC-ROC (0.942 vs 0.926). This result is noteworthy given that Transformer architectures have become dominant in NLP. Several factors may explain this:

1. **Dataset Size:** With 50,000 samples, the dataset may be insufficient for the Transformer to fully leverage its capacity. Research suggests Transformers benefit more from larger datasets (Liu et al., 2019).

2. **Sequence Length:** At 200 tokens maximum, sequences are relatively short. LSTMs can be more efficient for shorter sequences, while Transformers excel at very long contexts (Tay et al., 2021).

3. **Task Complexity:** Binary sentiment classification is relatively straightforward compared to tasks like machine translation where Transformers demonstrate clear advantages.

**Architectural Trade-offs:**

The LSTM's bidirectional processing effectively captures sequential context, which is well-suited for sentiment analysis where word order and negation patterns are important (Peters et al., 2018). The Transformer's parallel processing offers computational advantages during training but may be overkill for this task complexity.

**Attention Interpretability:**

The Transformer's attention visualization reveals which words drive predictions. High attention weights on sentiment-laden words (e.g., "excellent," "terrible," "boring") confirm that the model learns meaningful features. This interpretability is valuable for understanding model behavior and building trust in automated systems (Wiegreffe & Pinter, 2019).

**Generalization:**

Both models show good generalization with modest gaps between training and validation performance, indicating that early stopping and dropout effectively prevent overfitting. The balanced dataset simplified the learning task, as no class rebalancing techniques were necessary.

---

## 4. Conclusion and Reflection

### 4.1 Dataset Preparation Experience

**Medical Imaging:**

- Medical images required standardization due to variable dimensions and intensities
- Data augmentation proved essential given the limited training data, effectively expanding the dataset while preserving diagnostic content
- The inherent class imbalance in medical datasets reflects real-world distributions and poses challenges for model training

**Text Data:**

- Raw text required extensive preprocessing to remove HTML artifacts and standardize format
- Vocabulary construction involves trade-offs between coverage and model complexity
- Balanced datasets simplify training but are not always representative of real-world applications

### 4.2 Model Training Insights

**Validation Set Rationale:**

The validation set serves several critical purposes:

1. **Overfitting Detection:** Monitors generalization during training—when validation loss increases while training loss decreases, overfitting is occurring
2. **Early Stopping:** Enables stopping training at the optimal point before overfitting, saving the best model checkpoint
3. **Hyperparameter Tuning:** Allows comparing different configurations without contaminating the test set
4. **Unbiased Model Selection:** Provides a fair basis for choosing between model architectures

Without a proper validation set, there is no reliable way to determine when to stop training or which hyperparameters work best. Using the test set for these purposes would lead to overfitting to the test distribution.

**Training Dynamics:**

- Early stopping consistently prevented overfitting across all four models
- Different architectures required different learning rates for stable training
- Batch Normalization significantly stabilized CNN training
- Dropout regularization was essential for all models, though optimal rates differed

### 4.3 Effectiveness of Neural Network Designs

**Image Classification:**

| Aspect | CNN | Vision Transformer |
| ------ | --- | ------------------ |
| Accuracy | 73.72% | 74.52% |
| AUC-ROC | 0.9138 | 0.8856 |
| Parameters | 249,857 | 938,369 |
| Interpretability | Feature maps | Attention maps |
| Best For | Limited data, well-understood tasks | Large datasets, interpretability needs |

The CNN's inductive biases (translation equivariance, local connectivity) make it efficient for image classification with limited data. The ViT offers explicit attention-based interpretability but requires more parameters and typically benefits from larger datasets or pre-training.

**Sentiment Analysis:**

| Aspect | LSTM | Transformer |
| ------ | ---- | ----------- |
| Accuracy | 87.04% | 84.85% |
| AUC-ROC | 0.9422 | 0.9261 |
| Parameters | 1,939,713 | 2,081,665 |
| Processing | Sequential | Parallel |
| Best For | Sequential patterns, moderate data | Long sequences, large-scale applications |

The LSTM's sequential processing with bidirectional context proved effective for sentiment analysis on this dataset. While Transformers dominate modern NLP, they may not always be the optimal choice for every task and data regime.

### 4.4 Broader Insights

**Architecture Selection:**

There is no universally best architecture—selection should be based on task requirements, data availability, and interpretability needs. Traditional architectures (CNNs, LSTMs) remain competitive, especially with limited data.

**Attention Mechanisms:**

Self-attention provides valuable interpretability, showing which input regions or tokens influence predictions. This transparency is particularly important in high-stakes domains like medical diagnosis.

**Deep Learning Practicalities:**

- Proper data preprocessing is foundational to model success
- Regularization techniques (dropout, early stopping, augmentation) are essential for generalization
- Hyperparameter tuning significantly impacts performance
- Model complexity should match data availability

### 4.5 Third-Party Software and Libraries

This project utilized the following software libraries and frameworks:

| Library | Version | Purpose | Reference |
| ------- | ------- | ------- | --------- |
| PyTorch | 2.x | Deep learning framework | Paszke et al. (2019) |
| torchvision | 0.x | Image transforms and datasets | Paszke et al. (2019) |
| NumPy | 1.x | Numerical computing | Harris et al. (2020) |
| Pandas | 2.x | Data manipulation | McKinney (2010) |
| Matplotlib | 3.x | Visualization | Hunter (2007) |
| Seaborn | 0.x | Statistical visualization | Waskom (2021) |
| scikit-learn | 1.x | Evaluation metrics | Pedregosa et al. (2011) |
| KaggleHub | - | Dataset download | Kaggle (2024) |

---

## 5. References

Bengio, Y. (2012). Practical recommendations for gradient-based training of deep architectures. In *Neural networks: Tricks of the trade* (pp. 437-478). Springer. https://doi.org/10.1007/978-3-642-35289-8_26

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations*. https://arxiv.org/abs/2010.11929

Goldberg, Y. (2017). Neural network methods for natural language processing. *Synthesis Lectures on Human Language Technologies, 10*(1), 1-309. https://doi.org/10.2200/S00762ED1V01Y201703HLT037

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., ... Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357-362. https://doi.org/10.1038/s41586-020-2649-2

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263-1284. https://doi.org/10.1109/TKDE.2008.239

Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). *arXiv preprint arXiv:1606.08415*. https://arxiv.org/abs/1606.08415

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735

Holzinger, A., Langs, G., Denk, H., Zatloukal, K., & Müller, H. (2019). Causability and explainability of artificial intelligence in medicine. *Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery, 9*(4), e1312. https://doi.org/10.1002/widm.1312

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90-95. https://doi.org/10.1109/MCSE.2007.55

Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *International Conference on Machine Learning* (pp. 448-456). PMLR. https://arxiv.org/abs/1502.03167

Johnson, J. M., & Khoshgoftaar, T. M. (2019). Survey on deep learning with class imbalance. *Journal of Big Data, 6*(1), 1-54. https://doi.org/10.1186/s40537-019-0192-5

Kaggle. (2024). KaggleHub: Python library for accessing Kaggle resources. https://github.com/Kaggle/kagglehub

Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C., Liang, H., Baxter, S. L., McKeown, A., Yang, G., Wu, X., Yan, F., Dong, J., Prasadha, M. K., Pei, J., Ting, M., Zhu, J., Li, C., Hewett, S., Dong, J., Ziyar, I., ... Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122-1131. https://doi.org/10.1016/j.cell.2018.02.010

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations*. https://arxiv.org/abs/1412.6980

Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In *Advances in Neural Information Processing Systems* (pp. 1097-1105). https://doi.org/10.1145/3065386

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature, 521*(7553), 436-444. https://doi.org/10.1038/nature14539

Lin, M., Chen, Q., & Yan, S. (2014). Network in network. In *International Conference on Learning Representations*. https://arxiv.org/abs/1312.4400

Litjens, G., Kooi, T., Bejnordi, B. E., Setio, A. A. A., Ciompi, F., Ghafoorian, M., van der Laak, J. A., van Ginneken, B., & Sánchez, C. I. (2017). A survey on deep learning in medical image analysis. *Medical Image Analysis, 42*, 60-88. https://doi.org/10.1016/j.media.2017.07.005

Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. *arXiv preprint arXiv:1907.11692*. https://arxiv.org/abs/1907.11692

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning word vectors for sentiment analysis. In *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics* (pp. 142-150). https://aclanthology.org/P11-1015

McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference* (pp. 51-56). https://doi.org/10.25080/Majora-92bf1922-00a

Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient estimation of word representations in vector space. In *International Conference on Learning Representations*. https://arxiv.org/abs/1301.3781

Mooney, P. (2018). Chest X-ray images (Pneumonia). Kaggle. https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Murphy, K. P. (2012). *Machine learning: A probabilistic perspective*. MIT Press.

Nair, V., & Hinton, G. E. (2010). Rectified linear units improve restricted Boltzmann machines. In *International Conference on Machine Learning* (pp. 807-814). https://icml.cc/Conferences/2010/papers/432.pdf

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., ... Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems* (pp. 8024-8035). https://arxiv.org/abs/1912.01703

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html

Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep contextualized word representations. In *Proceedings of NAACL-HLT* (pp. 2227-2237). https://doi.org/10.18653/v1/N18-1202

Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., Ding, D., Bagul, A., Langlotz, C., Shpanskaya, K., Lungren, M. P., & Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv preprint arXiv:1711.05225*. https://arxiv.org/abs/1711.05225

Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing, 45*(11), 2673-2681. https://doi.org/10.1109/78.650093

Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*(1), 1-48. https://doi.org/10.1186/s40537-019-0197-0

Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In *International Conference on Learning Representations*. https://arxiv.org/abs/1409.1556

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929-1958. https://jmlr.org/papers/v15/srivastava14a.html

Tay, Y., Dehghani, M., Bahri, D., & Metzler, D. (2021). Efficient transformers: A survey. *ACM Computing Surveys, 55*(6), 1-28. https://doi.org/10.1145/3530811

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (pp. 5998-6008). https://arxiv.org/abs/1706.03762

Waskom, M. L. (2021). Seaborn: Statistical data visualization. *Journal of Open Source Software, 6*(60), 3021. https://doi.org/10.21105/joss.03021

Wiegreffe, S., & Pinter, Y. (2019). Attention is not not explanation. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing* (pp. 11-20). https://doi.org/10.48550/arXiv.1908.04626

World Health Organization. (2021). *Pneumonia fact sheet*. WHO. https://www.who.int/news-room/fact-sheets/detail/pneumonia
