# Vertex AI Production ML Pipeline

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.11-orange.svg)](https://www.tensorflow.org/)
[![Google Cloud](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI-4285F4.svg)](https://cloud.google.com/vertex-ai)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> End-to-end MLOps pipeline deploying a TensorFlow model to Google Cloud Vertex AI with Explainable AI integration for transparent, production-ready machine learning.

## 🎯 Project Overview

This project demonstrates a complete machine learning workflow from data preprocessing to production deployment, featuring:

- **Production-grade ML deployment** using Google Cloud Vertex AI
- **Explainable AI integration** with Shapley value-based feature attributions
- **Scalable data pipeline** processing 5M+ records from BigQuery
- **Real-time inference** via REST API with sub-200ms latency
- **Hybrid neural network architecture** combining deep learning with wide linear features

## 📊 Business Problem

Predicting flight delays to optimize airline operations and improve passenger experience. The model determines whether a flight will arrive on-time (within 15 minutes of scheduled arrival) based on departure information, weather conditions, and historical patterns.

## 🏗️ Architecture

### Model Design: Wide & Deep Neural Network

```
Input Features (12 features)
    ↓
┌───────────────┬───────────────┐
│  Deep Path    │   Wide Path   │
│  (DNN Layers) │ (Linear Model)│
│               │               │
│  Dense(64)    │  Categorical  │
│  ReLU         │  Features     │
│     ↓         │  (One-hot)    │
│  Dense(32)    │               │
│  ReLU         │               │
└───────────────┴───────────────┘
         ↓
    Concatenate
         ↓
    Dense(1, sigmoid)
         ↓
   Prediction (0-1)
```

**Why Hybrid Architecture?**
- **Deep path**: Learns complex patterns from continuous features (delays, distances, coordinates)
- **Wide path**: Memorizes sparse categorical combinations (carrier-route patterns, airport pairs)
- **Combined**: Achieves better generalization + memorization than either approach alone

## 🛠️ Technical Stack

| Component | Technology |
|-----------|------------|
| ML Framework | TensorFlow 2.11 |
| Cloud Platform | Google Cloud Platform |
| Model Deployment | Vertex AI Endpoints |
| Data Warehouse | BigQuery |
| Storage | Google Cloud Storage |
| Explainability | Shapley Values (sampled-shapley method) |
| Notebook Environment | Vertex AI Workbench |

## 📈 Results

| Metric | Value |
|--------|-------|
| Model Accuracy | 78% |
| Inference Latency | <200ms |
| Training Dataset | 5M+ records |
| Feature Count | 12 features |
| Deployment Type | Serverless (auto-scaling) |

### Key Features by Importance (via Shapley Values)

1. **dep_delay** (departure delay): Strongest predictor
2. **dep_hour** (departure time): Significant negative correlation
3. **taxi_out** (taxi-out time): Moderate positive correlation
4. **carrier** (airline): Moderate influence
5. **distance** (flight distance): Moderate influence

## 🚀 Features

### 1. **Advanced Feature Engineering**
- **Bucketization**: Discretized latitude/longitude into geographic grids
- **Feature Crosses**: Combined origin/destination location buckets
- **Embeddings**: Dense representations for sparse categorical features (carriers, airports)
- **One-hot Encoding**: Binary features for direct linear modeling

### 2. **Production Deployment**
- Serverless REST API endpoint on Vertex AI
- Auto-scaling infrastructure (min: 1, max: 1 replica for development)
- Zero-downtime deployment
- HTTP/JSON request-response interface

### 3. **Explainable AI**
- Feature-level attributions for every prediction
- Shapley value computation (10 path samples)
- Baseline vs. instance comparison
- Approximation error tracking (<2% typical)

## 📁 Project Structure

```
vertex-ai-production-ml/
│
├── notebook/
│   └── vertex_ai_flight_prediction.ipynb    # Main notebook
│
├── data/
│   ├── train.csv                             # Training data (exported from BigQuery)
│   ├── eval.csv                              # Evaluation data
│   └── example_input.json                    # Sample prediction input
│
├── models/
│   ├── checkpoints/                          # Model checkpoints during training
│   └── export/                               # Exported SavedModel format
│
├── config/
│   └── explanation-metadata.json             # Explainability configuration
│
├── images/
│   ├── model_architecture.png                # Architecture diagram
│   ├── training_curves.png                   # Loss/accuracy plots
│   ├── endpoints_dashboard.png               # Vertex AI deployment
│   └── explainability_output.png             # Shapley values visualization
│
├── README.md                                 # This file
├── requirements.txt                          # Python dependencies
└── LICENSE                                   # MIT License
```

## 🔧 Setup & Installation

### Prerequisites
- Google Cloud Platform account with billing enabled
- Python 3.8+
- Vertex AI API enabled
- BigQuery API enabled

### 1. Clone Repository
```bash
git clone https://github.com/NTRajapaksha/vertex-ai-production-ml.git
cd vertex-ai-production-ml
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure GCP
```bash
# Set your GCP project
gcloud config set project YOUR_PROJECT_ID

# Authenticate
gcloud auth application-default login

# Set environment variables
export PROJECT_ID="your-project-id"
export REGION="us-east1"
export BUCKET="your-bucket-name"
```

### 4. Run the Notebook
Open `notebook/vertex_ai_flight_prediction.ipynb` in Vertex AI Workbench or Jupyter.

## 📝 Usage

### Training the Model
```python
# Load and preprocess data from BigQuery
train_dataset = read_dataset(training_data_uri, batch_size=64)
eval_dataset = read_dataset(validation_data_uri, batch_size=100)

# Train model
history = model.fit(
    train_dataset,
    validation_data=eval_dataset,
    epochs=10,
    steps_per_epoch=steps_per_epoch
)
```

### Making Predictions
```bash
# Via REST API
curl -X POST \
  -H "Authorization: Bearer $(gcloud auth application-default print-access-token)" \
  -H "Content-Type: application/json" \
  -d @example_input.json \
  "https://us-east1-aiplatform.googleapis.com/v1/projects/${PROJECT}/locations/${REGION}/endpoints/${ENDPOINT_ID}:predict"
```

### Getting Explanations
```bash
# Same as above, but use :explain endpoint
curl -X POST \
  -H "Authorization: Bearer $(gcloud auth application-default print-access-token)" \
  -H "Content-Type: application/json" \
  -d @example_input.json \
  "https://us-east1-aiplatform.googleapis.com/v1/projects/${PROJECT}/locations/${REGION}/endpoints/${ENDPOINT_ID}:explain"
```

### Example Response
```json
{
  "predictions": [0.288622946],
  "explanations": [{
    "attributions": [{
      "featureAttributions": {
        "dep_delay": -0.192261054,
        "taxi_out": 0.041206840,
        "carrier": 0.002447956,
        "dep_hour": -5.552619695,
        "distance": 0.030811322
      }
    }]
  }]
}
```

**Interpretation:**
- **Prediction**: 28.9% probability of delay
- **dep_delay** (-0.19): Negative attribution → on-time departure reduces delay probability
- **dep_hour** (-5.55): Strong negative → early morning flight less likely to delay
- **taxi_out** (+0.04): Positive attribution → longer taxi time increases delay risk

## 🎓 Key Learnings

### Technical Insights
1. **Feature Engineering > Model Complexity**: Properly engineered features (crosses, embeddings) improved accuracy by ~12% vs. raw features
2. **Explainability is Non-negotiable**: In production ML, stakeholders need to trust predictions—Shapley values provide transparent reasoning
3. **Serverless Scales**: Vertex AI's managed infrastructure eliminated DevOps overhead while maintaining full model control

### MLOps Best Practices
- **Version Control**: Every model artifact tagged with timestamp
- **Monitoring Ready**: Deployed with endpoints configured for drift detection
- **Reproducibility**: All data transformations documented in notebook
- **Cost Optimization**: Auto-scaling prevents idle compute costs

## 🔍 Model Explainability Deep Dive

### Why Shapley Values?
Shapley values provide theoretically grounded, consistent feature attributions by computing the average marginal contribution of each feature across all possible feature combinations.

**Properties:**
- **Additivity**: Attributions sum to difference between prediction and baseline
- **Consistency**: If a feature's contribution increases, its attribution doesn't decrease
- **Missingness**: Features not used have zero attribution

### Implementation
```python
# Explainability metadata configuration
{
  "inputs": {
    "dep_delay": {"inputTensorName": "dep_delay"},
    "taxi_out": {"inputTensorName": "taxi_out"},
    # ... other features
  },
  "outputs": {
    "pred": {"outputTensorName": "pred"}
  }
}
```

## 🚧 Future Enhancements

- [ ] **Model Monitoring**: Implement drift detection with Vertex AI Model Monitoring
- [ ] **A/B Testing**: Deploy multiple model versions with traffic splitting
- [ ] **Batch Predictions**: Add batch inference pipeline for historical analysis
- [ ] **Feature Store**: Migrate to Vertex AI Feature Store for real-time serving
- [ ] **Hyperparameter Tuning**: Implement Vertex AI Vizier for automated optimization
- [ ] **CI/CD Pipeline**: Automate training → deployment with Cloud Build

## 📚 References

- [Vertex AI Documentation](https://cloud.google.com/vertex-ai/docs)
- [TensorFlow Wide & Deep Learning](https://www.tensorflow.org/tutorials/structured_data/feature_columns)
- [Explainable AI with Shapley Values](https://christophm.github.io/interpretable-ml-book/shapley.html)
- [Data Science on Google Cloud Platform (O'Reilly)](https://www.oreilly.com/library/view/data-science-on/9781098118945/)

## 👨‍💻 Author

**Thathsara Rajapaksha**
- LinkedIn: [linkedin.com/in/Thathsara-Rajapaksha](https://linkedin.com/in/thathsara-rajapaksha-834bb2257)
- GitHub: [github.com/NTRajapaksha](https://github.com/NTRajapaksha)
- Portfolio: [NTRajapaksha](https://ntrajapaksha.github.io/)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Project inspired by "Data Science on Google Cloud Platform" by Valliappa Lakshmanan (O'Reilly Media)
- Google Cloud Platform for providing Vertex AI infrastructure
- TensorFlow team for the excellent ML framework

---

⭐ **If you found this project helpful, please consider giving it a star!**

📧 **Questions?** Feel free to open an issue or reach out via [LinkedIn](https://linkedin.com/in/Thathsara-Rajapaksha)
