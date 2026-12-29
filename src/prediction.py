import torch
from model import IntentClassifier
from labels import label_mapping
from preprocessing import process
from softmax import softmax
from dataset import load_dataset

dataset = load_dataset()

print(dataset["Sentiment"].value_counts())

checkpoint = torch.load("intent_model.pth", weights_only=True)
vocab = checkpoint["vocab"]

model = IntentClassifier(len(vocab))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

id_to_label = {v: k for k, v in label_mapping.items()}
# with torch.no_grad():
#     while True:
#         text = input("\nEnter a comment (or 'q' to quit): ")
#         if text.lower() == "q":
#             break
#         logits = model(process(text, vocab))
#         probs = softmax(logits)
#         pred_id = torch.argmax(probs).item()
#         print(f"-> {id_to_label[pred_id]} ({probs[pred_id]:.1%})")