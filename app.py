import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# Load saved model
model = BertForSequenceClassification.from_pretrained("bert-news-classifier")
tokenizer = BertTokenizer.from_pretrained("bert-news-classifier")

labels = ["World", "Sports", "Business", "Sci/Tech"]

st.title("News Topic Classifier using BERT")

text = st.text_area("Enter News Headline")

if st.button("Classify"):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    prediction = torch.argmax(outputs.logits, dim=1).item()
    st.success(f"Predicted Category: {labels[prediction]}")
