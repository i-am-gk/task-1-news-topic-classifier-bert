# Task 1: News Topic Classifier using BERT

## Objective
Fine-tune a BERT transformer model to classify news headlines into four categories using the AG News dataset.

## Dataset
AG News Dataset (Hugging Face)

Categories:
- World
- Sports
- Business
- Sci/Tech

## Model
bert-base-uncased (Fine-tuned)

## Methodology
- Tokenization using BertTokenizer
- Fine-tuning using Hugging Face Trainer API
- Evaluation using Accuracy and F1-score
- Model saving and inference testing
- Deployment using Streamlit

## Results
Accuracy: 90.2%  
F1-score: 90.18%

## Deployment

Run locally:

streamlit run app.py

## Key Learnings
- Transformer fine-tuning
- Transfer learning
- NLP classification
- Model deployment
- Production pipeline structure
