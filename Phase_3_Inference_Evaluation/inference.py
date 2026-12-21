import os
import sys
from functools import lru_cache
import torch

sys.path.append(os.path.abspath('.'))

from Phase_1_Preprocessing.data_preprocessing import load_vocab, encode_text, DEVICE
from Phase_2_Model_Training.model import load_model, checkpoint_path


@lru_cache(maxsize=1)
def get_vocab():
    return load_vocab()


@lru_cache(maxsize=None)
def get_model(pooling):
    path = checkpoint_path(pooling)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Please train first: python -m Phase_2_Model_Training.train --pooling {pooling}")
    return load_model(path, DEVICE)


def predict_sentiment(text, pooling="attention"):
    """Returns: label, positive_probability, tokens, attention_weights (maxpool find none)."""
    vocab = get_vocab()
    model = get_model(pooling)

    tokens, ids = encode_text(text, vocab)
    x = torch.tensor([ids], dtype=torch.int64).to(DEVICE)
    lengths = torch.tensor([len(ids)], dtype=torch.int64)

    with torch.no_grad():
        logits, attn = model(x, lengths, return_attention=True)
    prob = torch.sigmoid(logits).item()

    if prob >= 0.65:
        label = "Positive"
    elif prob <= 0.35:
        label = "Negative"
    else:
        label = "Uncertain / Mixed"

    weights = attn[0].cpu().tolist() if attn is not None else None
    return label, prob, tokens, weights


if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 3: LIVE SENTIMENT PREDICTOR (attention model)")
    print("Type 'exit' or 'quit' to close the program.")
    print("=" * 60)

    while True:
        text = input("\nEnter a movie review: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        label, prob, tokens, weights = predict_sentiment(text)
        print(f"Prediction: {label} (Positive probability: {prob:.4f})")
        if weights and tokens:
            top = sorted(zip(tokens, weights), key=lambda p: p[1], reverse=True)[:3]
            print("Important words:", ", ".join(f"{t} ({w:.2f})" for t, w in top))
