import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CKPT_DIR = "Phase_2_Model_Training/checkpoints"


def checkpoint_path(pooling):
    return f"{CKPT_DIR}/best_lstm_{pooling}_sst.pth"


class SentimentLSTM(nn.Module):
    """Bi-LSTM + (attention or max-pooling) + final hidden state."""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim,
                 n_layers, dropout, pad_idx=0, pooling="attention", pretrained=None):
        super().__init__()
        if pooling not in ("attention", "maxpool"):
            raise ValueError("pooling 'attention' or 'maxpool' hona chahiye")
        self.pooling = pooling

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        if pretrained is not None:
            self.embedding.weight.data.copy_(pretrained)

        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers,
                            bidirectional=True, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0)

        if pooling == "attention":
            self.attn_proj = nn.Linear(hidden_dim * 2, hidden_dim * 2)
            self.attn_score = nn.Linear(hidden_dim * 2, 1, bias=False)

        # final hidden (2h) + pooled vector (2h) = 4h
        self.fc = nn.Linear(hidden_dim * 4, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text, lengths, return_attention=False):
        embedded = self.dropout(self.embedding(text))

        packed = pack_padded_sequence(embedded, lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed_out, (hidden, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True)    # [B, T, 2h]

        mask = torch.arange(out.size(1), device=out.device)[None, :] < lengths.to(out.device)[:, None]

        attn = None
        if self.pooling == "attention":
                    scores = self.attn_score(torch.tanh(self.attn_proj(out))).squeeze(2)   
                    scores = scores.masked_fill(~mask, -1e9)                               
                    attn = torch.softmax(scores, dim=1)
                    pooled = torch.bmm(attn.unsqueeze(1), out).squeeze(1)                  
        else:
            pooled = out.masked_fill(~mask.unsqueeze(2), -1e9).max(dim=1).values
        
        final = torch.cat((hidden[-2], hidden[-1]), dim=1)
        features = self.dropout(torch.cat((final, pooled), dim=1))
        logits = self.fc(features).squeeze(1)
        
        if return_attention:
            return logits, attn          
        return logits


def load_model(path, device):
    ckpt = torch.load(path, map_location=device)
    model = SentimentLSTM(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    x = torch.randint(2, 1000, (4, 30))
    lengths = torch.tensor([30, 20, 10, 5])
    for pooling in ("attention", "maxpool"):
        m = SentimentLSTM(1000, 100, 64, 1, 2, 0.5, pooling=pooling)
        logits, attn = m(x, lengths, return_attention=True)
        print(pooling, "->", logits.shape, None if attn is None else attn.shape)
