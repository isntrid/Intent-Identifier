import torch
from model import IntentClassifier
from labels import label_mapping
from dataset import load_dataset
from preprocessing import process, create_vocab
from softmax import softmax

dataset = load_dataset()
vocab = create_vocab(dataset)
model = IntentClassifier(len(vocab))

loss_function = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

epochs = 20

for epoch in range(epochs):
    total_loss = 0.0

    for _, row in dataset.iterrows():
        text = row["Comment"]
        label_str = str(row["Sentiment"]).strip().lower()
        target = torch.tensor(label_mapping[label_str], dtype=torch.long)

        x = process(text, vocab)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_function(logits, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/{epochs} | Total Loss: {total_loss:.4f}")

torch.save({
    "model_state_dict": model.state_dict(),
    "vocab": vocab,
}, "intent_model.pth")
print("Saved model to intent_model.pth")