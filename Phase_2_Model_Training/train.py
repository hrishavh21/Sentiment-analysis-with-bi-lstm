import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath('.'))

from Phase_1_Preprocessing.data_preprocessing import get_dataloaders, DEVICE, PAD_IDX
from Phase_2_Model_Training.model import SentimentLSTM, checkpoint_path, CKPT_DIR


EMBEDDING_DIM = 100
HIDDEN_DIM = 256
OUTPUT_DIM = 1
N_LAYERS = 2
DROPOUT = 0.5
LEARNING_RATE = 0.001
EPOCHS = 15
PATIENCE = 3
CLIP = 1.0

GLOVE_PATH = "glove.6B.100d.txt"      


def build_glove_matrix(vocab, path, dim):
    if not os.path.exists(path):
        print("GloVe file not found, embeddings will be trained randomly.")
        return None
    print("GloVe loading...")
    matrix = torch.randn(len(vocab), dim) * 0.1
    matrix[PAD_IDX] = 0
    found = 0
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if parts[0] in vocab:
                matrix[vocab[parts[0]]] = torch.tensor([float(v) for v in parts[1:]])
                found += 1
    print(f"GloVe vectors found: {found}/{len(vocab)} words")
    return matrix


def accuracy_from_logits(logits, labels):
    return ((torch.sigmoid(logits) >= 0.5).float() == labels).float().mean().item()


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0, 0
    for text, lengths, labels in loader:
        optimizer.zero_grad()
        logits = model(text, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, labels)
    return total_loss / len(loader), total_acc / len(loader)


def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0, 0
    with torch.no_grad():
        for text, lengths, labels in loader:
            logits = model(text, lengths)
            total_loss += criterion(logits, labels).item()
            total_acc += accuracy_from_logits(logits, labels)
    return total_loss / len(loader), total_acc / len(loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", choices=["attention", "maxpool"], default="attention")
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = checkpoint_path(args.pooling)
    print(f"Using device: {DEVICE} | pooling: {args.pooling}")

    train_loader, val_loader, imdb_test_loader, sst_test_loader, vocab_size, vocab = get_dataloaders()
    pretrained = build_glove_matrix(vocab, GLOVE_PATH, EMBEDDING_DIM)

    config = dict(vocab_size=vocab_size, embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM,
                  output_dim=OUTPUT_DIM, n_layers=N_LAYERS, dropout=DROPOUT,
                  pad_idx=PAD_IDX, pooling=args.pooling)
    model = SentimentLSTM(**config, pretrained=pretrained).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss, bad_epochs = float('inf'), 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print("\nStarting Training...")
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc = evaluate_model(model, val_loader, criterion)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)

        print(f"\n--- Epoch {epoch}/{EPOCHS} ---")
        print(f"Train Loss: {tr_loss:.3f} | Train Acc: {tr_acc*100:.2f}%")
        print(f"Valid Loss: {va_loss:.3f} | Valid Acc: {va_acc*100:.2f}%")

        if va_loss < best_val_loss:
            best_val_loss, bad_epochs = va_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "config": config}, ckpt_path)
            print(">> Best model saved")
        else:
            bad_epochs += 1
            print(f"No improvement ({bad_epochs}/{PATIENCE})")
            if bad_epochs >= PATIENCE:
                print("Early stopping!")
                break

    
    best = SentimentLSTM(**config).to(DEVICE)
    best.load_state_dict(torch.load(ckpt_path, map_location=DEVICE)["model_state_dict"])
    imdb_loss, imdb_acc = evaluate_model(best, imdb_test_loader, criterion)
    sst_loss, sst_acc = evaluate_model(best, sst_test_loader, criterion)
    print(f"\n===== FINAL TEST RESULTS ({args.pooling}) =====")
    print(f"IMDB  (long reviews)  : Loss {imdb_loss:.3f} | Acc {imdb_acc*100:.2f}%")
    print(f"SST-2 (short phrases) : Loss {sst_loss:.3f} | Acc {sst_acc*100:.2f}%")

    try:
        import matplotlib.pyplot as plt
        os.makedirs("plots", exist_ok=True)
        for name, a, b in (("loss", "train_loss", "val_loss"), ("accuracy", "train_acc", "val_acc")):
            plt.figure(figsize=(8, 5))
            plt.plot(history[a], label="Train")
            plt.plot(history[b], label="Validation")
            plt.xlabel("Epoch"); plt.ylabel(name.capitalize()); plt.legend()
            plt.title(f"{args.pooling}: Train vs Validation {name.capitalize()}")
            plt.savefig(f"plots/{args.pooling}_{name}_graph.png")
            plt.close()
        print("Plots saved in plots/ folder")
    except ImportError:
        print("matplotlib not installed, plots skip (pip install matplotlib)")

    print("\nPhase 2 Model Training is Complete!")
