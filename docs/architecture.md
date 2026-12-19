# SarcasTone Architecture

```mermaid
flowchart LR
  TXT["Utterance Text"] --> BERT["DistilBERT (768-d)"]
  AUD["Speech Audio"] --> LIB["Librosa (283-d) + RBF-SVM"]
  BERT --> INC["Sentiment-Tone Incongruity Engine"]
  LIB --> INC
  BERT --> MLP["Naive MLP Fusion (1051-d)"]
  LIB --> MLP
```
