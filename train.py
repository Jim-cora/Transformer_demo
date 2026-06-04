import torch
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from Toydataset import load_vocab, encode_text
import torch.optim as optim
from dataloader import train_dataloader
from net.network import *
import matplotlib.pyplot as plt


def train():
    print('Start training...')
    print('cuda: ', torch.cuda.is_available())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerEncoder(
        num_classes=2,
        d_model=64,
        num_heads=4,
        num_layers=2,
        vocab_size=125
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    loader = train_dataloader()

    print(next(model.parameters()).device)
    for epoch in range(10):
        toll_loss = 0
        pbar = tqdm(loader, desc=f'Epoch {epoch}')
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            out, _ = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            toll_loss += loss.item()
            # running_loss += loss.item()
            pbar.set_postfix(avg_loss=toll_loss/(epoch+1))

        # print(f"\n epoch {epoch} \t"
        #       f"avgLoss: {toll_loss / len(loader):.4f}")
    torch.save(model.state_dict(), 'model.pt')
    print('model saved')


def infer():
    model = TransformerEncoder(
        num_classes=2,
        d_model=32,
        num_heads=4,
        num_layers=2,
        vocab_size=10
    )
    model.load_state_dict(torch.load('model.pt', weights_only=False))
    x = torch.tensor([
        [5,4,9,9,9]
    ])

    with torch.no_grad():
        logits, _ = model(x)

        pred = logits.argmax(dim=1)
    print(pred)


def test():
    model = TransformerEncoder(
        num_classes=2,
        d_model=32,
        num_heads=4,
        num_layers=2,
        vocab_size=10
    )
    model.load_state_dict(torch.load('model.pt', weights_only=False))
    correct = 0
    total = 0

    model.eval()

    with torch.no_grad():
        for x, y in train_dataloader():
            logits = model(x)

            pred = logits.argmax(dim=1)

            correct += (pred == y).sum().item()

            total += y.size(0)

    print(
        f"acc = {correct / total:.4f}"
    )

def demo():
    model = TransformerEncoder(
        num_classes=2,
        d_model=32,
        num_heads=4,
        num_layers=2,
        vocab_size=10
    )
    model.load_state_dict(torch.load('model.pt', weights_only=False))
    model.eval()
    x = torch.tensor([[1, 2, 3, 4, 5]])
    # x = torch.tensor([[9, 9, 9, 9, 9]])
    out_logits, attn = model(x)

    # attn_map = attn[0][0,0]
    # print(attn_map)
    # plt.figure(figsize=(6, 6))
    #
    # plt.imshow(attn_map.detach().cpu().numpy())
    # plt.colorbar()
    # plt.xlabel("Key")
    # plt.ylabel("Query")
    # plt.title("Attention Map")
    # plt.show()

    for i in range(4):
        plt.figure()
        plt.imshow(
            attn[0][0, i].detach().cpu().numpy()
        )
        plt.title(f"Head {i}")
        plt.colorbar()
        plt.show()
    # print(attn[1].shape)  # output: torch.Size([1, 4, 5, 5])

def demo2():
    model = TransformerEncoder(
        num_classes=2,
        d_model=64,
        num_heads=4,
        num_layers=2,
        vocab_size=125
    )
    model.load_state_dict(
        torch.load("model.pt")
    )
    model.eval()
    # text = "这个电影很好看"
    text = input("Input text: ")
    vocobs = load_vocab("dataset/vocab.json")
    ids = encode_text(
        text,
        vocobs,
        max_len=32
    )

    x = torch.tensor(
        [ids],
        dtype=torch.long
    )

    with torch.no_grad():

        logits, attns = model(x)

        pred = logits.argmax(dim=1)

    print("正在进行情感分析:")
    print("用户提到:", text)

    print(
        "情感:",
        "正面" if pred.item() == 1 else "负面"
    )

if __name__ == '__main__':
    # train()
    demo2()
    # infer()
