import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        hidden_dim=128,
        max_length=128,
    ):
        super().__init__()

        self.max_length = max_length
        d = embedding_dim

        def parameter(*shape):
            return nn.Parameter(torch.randn(*shape) * 0.02)

        self.weight = parameter(vocab_size, d)
        self.position_weight = parameter(max_length, d)

        self.W_q = parameter(d, d)
        self.W_k = parameter(d, d)
        self.W_v = parameter(d, d)

        self.W_o = parameter(d, d)
        self.b_o = nn.Parameter(torch.zeros(d))

        self.norm1 = nn.LayerNorm(d)

        self.W1 = parameter(d, hidden_dim)
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.W2 = parameter(hidden_dim, d)
        self.b2 = nn.Parameter(torch.zeros(d))

        self.norm2 = nn.LayerNorm(d)

        self.W_vocab = parameter(d, vocab_size)
        self.b_vocab = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, ids):
        # ids: (T,), без батчей в первом примере
        T = ids.shape[0]

        if not 1 <= T <= self.max_length:
            raise ValueError(
                f"Нужно от 1 до {self.max_length} токенов."
            )

        positions = torch.arange(T, device=ids.device)
        X = self.weight[ids] + self.position_weight[positions]

        Q = X @ self.W_q
        K = X @ self.W_k
        V = X @ self.W_v

        scores = Q @ K.T / math.sqrt(Q.shape[-1])

        future_mask = torch.triu(
            torch.ones(T, T, device=ids.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(future_mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)
        attention_output = (
            attention_weights @ V
        ) @ self.W_o + self.b_o

        H = self.norm1(X + attention_output)

        hidden = torch.relu(H @ self.W1 + self.b1)
        ffn_output = hidden @ self.W2 + self.b2

        block_output = self.norm2(H + ffn_output)

        return block_output @ self.W_vocab + self.b_vocab


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=10):
    model.eval()

    ids = torch.tensor(
        tokenizer.encode(prompt, add_special_tokens=False),
        dtype=torch.long,
        device=model.weight.device,
    )

    if ids.numel() == 0:
        raise ValueError("Начальная фраза не должна быть пустой.")

    for _ in range(max_new_tokens):
        context = ids[-model.max_length:]

        logits = model(context)
        next_id = logits[-1].argmax().view(1)

        ids = torch.cat([ids, next_id])

    return tokenizer.decode(ids.tolist())


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")

    text = (
        "The cat eats fish. "
        "The dog likes walks. "
        "The bird can fly. "
        "The cat likes sleep."
    )

    all_ids = torch.tensor(
        tokenizer.encode(text, add_special_tokens=False),
        dtype=torch.long,
    )

    input_ids = all_ids[:-1]
    target_ids = all_ids[1:]

    model = GPT(
        vocab_size=len(tokenizer),
        embedding_dim=32,
        hidden_dim=128,
        max_length=128,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

    model.train()

    for step in range(501):
        optimizer.zero_grad()

        logits = model(input_ids)
        loss = F.cross_entropy(logits, target_ids)

        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            with torch.no_grad():
                accuracy = (
                    logits.argmax(dim=-1) == target_ids
                ).float().mean()

            print(
                f"step={step:3d} | "
                f"loss={loss.item():.4f} | "
                f"accuracy={accuracy.item():.1%}"
            )

    print(generate(model, tokenizer, "The humans like", max_new_tokens=8))


if __name__ == "__main__":
    main()
