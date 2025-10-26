# 💳 Credit Card Fraud Detection Using Azure Machine Learning Studio

## 🧠 Project Overview

This project demonstrates how to build a **Credit Card Fraud Detection** model using **Azure Machine Learning Studio**.  
It uses **Automated Machine Learning (AutoML)** to train and deploy a classification model capable of detecting fraudulent credit card transactions in real time.

Ideal roles for this project include:
- Data Analyst  
- Data Scientist  
- Machine Learning Engineer  
- Azure AI Engineer  

---

## 📘 Table of Contents

1. [Introduction](#introduction)  
2. [Overview and Key Concepts](#overview-and-key-concepts)  
3. [Documentation Links](#documentation-links)  
4. [Pre-Requisites](#pre-requisites)  
5. [Cost Estimate](#cost-estimate)  
6. [Create Azure ML Workspace & Launch Studio](#create-azure-ml-workspace--launch-studio)  
7. [Create Compute Instance Resource](#create-compute-instance-resource)  
8. [Import Dataset from Local Files](#import-dataset-from-local-files)  
9. [Create Automated ML Job](#create-automated-ml-job)  
10. [Deploy Predictive Service](#deploy-predictive-service)  
11. [Test Model Endpoint in JupyterLab](#test-model-endpoint-in-jupyterlab)  
12. [Share Your Learning](#share-your-learning)  
13. [Clean Up Resources](#clean-up-resources)  
14. [Troubleshooting](#troubleshooting)  
15. [Summary](#summary)  

---

## 🏁 Introduction

Credit card fraud is a major global issue causing significant financial losses.  
Traditional methods like manual reviews and rule-based systems are slow and ineffective at scale.

**Machine Learning (ML)** provides a powerful solution to detect fraud in real time with high accuracy.  
Using **Azure Machine Learning Studio**, we can build, train, and deploy an intelligent model that identifies fraudulent transactions efficiently.

---

## ⚙️ Overview and Key Concepts

### 🧩 Azure Machine Learning Workspace
A managed cloud environment on Azure for organizing and managing ML resources like datasets, models, and compute instances.

### 💻 Azure Machine Learning Compute
A scalable cloud computing service used for training and deploying ML models.

### 🤖 Automated Machine Learning (AutoML)
Automates key ML processes such as algorithm selection, hyperparameter tuning, and model evaluation—perfect for users of all skill levels.

### 🧪 Azure Machine Learning Studio
A web-based platform that provides a visual interface for building, training, and deploying ML models with minimal coding.

---

## 🔗 Documentation Links

- [What is Azure Machine Learning?](https://learn.microsoft.com/en-us/azure/machine-learning/overview-what-is-azure-machine-learning?view=azureml-api-2)  
- [What is Automated ML?](https://learn.microsoft.com/en-us/azure/machine-learning/concept-automated-ml?view=azureml-api-2)  
- [Azure Machine Learning Studio Overview](https://learn.microsoft.com/en-us/shows/ai-show/azure-machine-learning-studio)

---

## ✅ Pre-Requisites

- Active **Azure account** (Free Trial or Pay-As-You-Go)  
- Download the dataset: `CreditCard.csv`  
- Basic understanding of **classification models**

---

## 💰 Cost Estimate

| Resource | Approx. Cost | Description |
|-----------|---------------|-------------|
| Workspace | Minimal | No direct cost; storage incurs minor charges |
| Compute Instance | ~$0.38/hour | 5 hours ≈ $1.90 |
| Dataset Storage | ~$0.02/month | For 1 GB in Blob Storage |
| AutoML Experiment | ~$1.90 | 5-hour run |
| Model Deployment | ~$36/month | A1_v2 instance if run continuously |

🔗 [Azure Machine Learning Pricing](https://azure.microsoft.com/en-in/pricing/details/machine-learning/)

---

## 🚀 Create Azure ML Workspace & Launch Studio

1. Open [Azure Portal](https://portal.azure.com)  
2. Search **Azure Machine Learning** → Click **+Create**
3. Configure:
   - **Subscription:** Your Azure Subscription  
   - **Resource Group:** `DetectK21` (new or existing)  
   - **Workspace Name:** e.g., `frauddetectionmlws`  
   - **Region:** `East US`  
   - **Default Services:** Storage Account, Key Vault, Application Insights  
4. Click **Review + Create → Create**
5. Once deployment completes, click **Go to Resource → Launch Studio**

---

## 🖥️ Create Compute Instance Resource

1. In Azure ML Studio, go to **Manage → Compute → +New**
2. Configure:
   - **Name:** `fraudcompute`  
   - **VM Type:** CPU  
   - **VM Size:** `Standard_DS11_v2`
3. Click **Review + Create → Create**
4. Wait until the status shows **Running**

---

## 📂 Import Dataset from Local Files

1. Go to **Assets → Data → +Create**
2. Configure:
   - **Name:** `Creditcard1`  
   - **Type:** `Tabular`
3. Choose **From Local Files → Next**
4. Select **Azure Blob Store → workspaceblobstore**
5. Upload `CreditCard.csv`
6. Configure:
   - File format: `Delimited`  
   - Delimiter: `Comma`  
   - Encoding: `UTF-8`  
   - Header: `First row only`
7. Click **Next → Create**

---

## 🤖 Create Automated ML Job

1. Go to **Authoring → Automated ML → +New Automated ML Job**
2. Configure:
   - **Job Name:** `detectfraud`
   - **Experiment Name:** `FraudDetection`
3. Task Type: **Classification**
4. Select Dataset: `Creditcard1`
5. Target Column: `Class`
6. Under Compute:
   - Create new **Compute Cluster**
   - **Name:** `CreditDetection`
   - **VM Size:** `Standard_DS3_v2`
7. Click **Submit training job**
8. Wait (≈15–20 mins) for AutoML to finish running experiments.

---

## ⚡ Deploy Predictive Service

1. Once the job completes, go to the **Best Model**
2. Click **Deploy → Real-Time Endpoint**
3. Configure:
   - **Endpoint Name:** `frauddetection1`  
   - **Deployment Name:** `frauddetection-deploy`  
   - **VM Type:** `CPU`  
   - **Instance Count:** 2  
   - **Inferencing Data Collection:** Enabled
4. Click **Deploy**
5. Monitor status under **Endpoints → frauddetection1**

---

## 🧪 Test Model Endpoint in JupyterLab

1. Open **Compute → JupyterLab**
2. Select **Python 3.8 - AzureML**
3. Go to the endpoint **Consume** tab and copy:
   - **Python Code**
   - **Endpoint URL**
   - **API Key**
4. Paste and run this test script in Jupyter:

```python
import urllib.request
import json
import os
import ssl

def allowSelfSignedHttps(allowed):
    if allowed and not os.environ.get('PYTHONHTTPSVERIFY', '') and getattr(ssl, '_create_unverified_context', None):
        ssl._create_default_https_context = ssl._create_unverified_context

allowSelfSignedHttps(True)

data = {
  "input_data": {
    "columns": [
      "Time","V1","V2","V3","V4","V5","V6","V7","V8","V9","V10","V11",
      "V12","V13","V14","V15","V16","V17","V18","V19","V20","V21","V22",
      "V23","V24","V25","V26","V27","V28","Amount"
    ],
    "index": [0],
    "data": [[0,-1.3598,-0.0727,2.5363,1.3781,-0.3383,0.4623,0.2395,0.0986,0.3637,0.0907,
              -0.5515,-0.6178,-0.9913,-0.3111,1.4681,-0.4704,0.2079,0.0257,0.4039,
              0.2514,-0.0183,0.2778,-0.1104,0.0669,0.1285,-0.1891,0.1335,-0.0210,149.62]]
}}

body = str.encode(json.dumps(data))
url = 'https://<your-endpoint>.eastus.inference.ml.azure.com/score'
api_key = '<your-api-key>'
headers = {'Content-Type':'application/json', 'Authorization':('Bearer '+ api_key)}

req = urllib.request.Request(url, body, headers)

try:
    response = urllib.request.urlopen(req)
    result = response.read()
    print(result)
except urllib.error.HTTPError as error:
    print("The request failed with status code:", error.code)
    print(error.info())
    print(error.read().decode("utf8", 'ignore'))
