import os
import re
import pickle
import torch
from collections import Counter
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


MAX_VOCAB_SIZE = 25000
MAX_LENGTH = 400
BATCH_SIZE = 64
VAL_SPLIT = 0.1            
SST_TRAIN_SIZE = 30000     
SST_VAL_SIZE = 2000        
SEED = 42
PAD_IDX = 0
UNK_IDX = 1
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


VOCAB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab_mix.pkl")



def normalize(text):
    text = text.replace("’", "'").replace("`", "'")      
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)                 
    text = re.sub(r"-lrb-|-rrb-", " ", text)               
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return text


def tokenizer(text):
    return re.findall(r"[a-z0-9']+|[.,!?;]", normalize(text))


def encode_text(text, vocab):
    tokens = tokenizer(text)[:MAX_LENGTH]
    if not tokens:
        return [], [UNK_IDX]
    return tokens, [vocab.get(t, UNK_IDX) for t in tokens]



def _to_list(ds, text_col):
    return [{"text": t, "label": int(l)} for t, l in zip(ds[text_col], ds["label"])]


def get_splits():
    from datasets import load_dataset
    imdb = load_dataset("stanfordnlp/imdb")
    sst = load_dataset("stanfordnlp/sst2")

    imdb_split = imdb['train'].train_test_split(test_size=VAL_SPLIT, seed=SEED)
    imdb_train = _to_list(imdb_split['train'], 'text')
    imdb_val = _to_list(imdb_split['test'], 'text')
    imdb_test = _to_list(imdb['test'], 'text')

    sst_full = sst['train'].shuffle(seed=SEED)
    sst_val = _to_list(sst_full.select(range(SST_VAL_SIZE)), 'sentence')
    sst_train = _to_list(sst_full.select(range(SST_VAL_SIZE, SST_VAL_SIZE + SST_TRAIN_SIZE)), 'sentence')
    sst_test = _to_list(sst['validation'], 'sentence')

    return {
        "train": imdb_train + sst_train,
        "val": imdb_val + sst_val,
        "imdb_test": imdb_test,
        "sst_test": sst_test,
    }


def build_vocab(train_data):
    counter = Counter()
    for item in train_data:
        counter.update(tokenizer(item['text']))
    vocab = {'<pad>': PAD_IDX, '<unk>': UNK_IDX}
    for word, _ in counter.most_common(MAX_VOCAB_SIZE):
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


def load_vocab():
    if not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError(
            "vocab_mix.pkl not found. Please run training first: "
            "python -m Phase_2_Model_Training.train --pooling attention")
    with open(VOCAB_PATH, "rb") as f:
        return pickle.load(f)


def get_dataloaders():
    print("Loading datasets (IMDB + SST-2)...")
    splits = get_splits()

    if os.path.exists(VOCAB_PATH):
        vocab = load_vocab()
    else:
        print("Building vocabulary (on train data)...")
        vocab = build_vocab(splits["train"])
        with open(VOCAB_PATH, "wb") as f:
            pickle.dump(vocab, f)

    def collate_batch(batch):
        texts, labels, lengths = [], [], []
        for item in batch:
            ids = encode_text(item['text'], vocab)[1]
            texts.append(torch.tensor(ids, dtype=torch.int64))
            lengths.append(len(ids))
            labels.append(item['label'])
        padded = pad_sequence(texts, padding_value=PAD_IDX, batch_first=True)
        return (padded.to(DEVICE),
                torch.tensor(lengths, dtype=torch.int64),
                torch.tensor(labels, dtype=torch.float32).to(DEVICE))

    def make(name, shuffle):
        return DataLoader(splits[name], batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate_batch)

    print(f"Vocab: {len(vocab)} | Train: {len(splits['train'])} | Val: {len(splits['val'])} | "
          f"IMDB test: {len(splits['imdb_test'])} | SST-2 test: {len(splits['sst_test'])}")

    return (make("train", True), make("val", False),
            make("imdb_test", False), make("sst_test", False),
            len(vocab), vocab)


if __name__ == "__main__":
    tr, va, imdb_te, sst_te, vocab_size, vocab = get_dataloaders()
    text, lengths, labels = next(iter(tr))
    print("Text batch:", text.shape, "| Lengths:", lengths.shape, "| Labels:", labels.shape)
    print("Phase 1 Preprocessing completed successfully!")
