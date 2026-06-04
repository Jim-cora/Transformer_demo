import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from Toydataset import ToyDataset, NLPDataset, build_vocab, save_vocab
import random
import pandas as pd

texts =[
    "好看",
    "精彩",
    "优秀",
    "感人",
    "震撼",
    "有趣",
    "出色",
    "完美",
    "精彩绝伦",
    "令人惊喜",
    "难看",
    "无聊",
    "糟糕",
    "失望",
    "垃圾",
    "平庸",
    "尴尬",
    "拖沓",
    "令人反感",
    "这个电影{}",
    "这部电影非常{}",
    "我觉得这部电影{}",
    "这是一部{}的电影",
    "观看体验十分{}",
    "整体来说电影{}",
    "剧情非常{}",
    "演员表现十分{}",
    "影片质量{}",
    "电影内容{}",
    "这个{}{}",
    "这部{}非常{}",
    "我觉得这个{}{}",
    "整体来看{}{}",
    "这个{}也太{}了吧",
    "这个{}演员表现十分{}",
    "这个{}感觉主角演的{}",
    "这个{}演员感觉演的{}",
    "这部{}剧情真的很{}",
    "这部{}看得让人感觉有点{}",
    "这个{}节奏有点{}",
    "这部{}结尾特别{}",
    "这部{}配乐非常{}",
    "这个{}感觉导演拍得比较{}",
    "整部{}给人一种{}的感觉",
    "这部{}比我想的还要{}",
    "看完这个{}真的觉得{}",
    "这个{}让我觉得{}",
    "这个{}真的有点{}",
    "说实话这个{}挺{}的",
    "这个{}居然比我预期还{}",
    "这个{}真的是{}到不行",
    "这个{}看完只想说{}",
    "这个{}完全没有我想象的{}",
    "这个{}一点也不{}",
    "这个{}并不{}",
    "这个{}没有那么{}",
    "这个{}其实不是{}",
    "电影",
    "电视剧",
    "综艺",
    "动画片",
    "纪录片"
]
data_path = "dataset/sentiment_cn.csv"
df = pd.read_csv(data_path)
vocab = build_vocab(texts)
save_vocab(vocab, "dataset/vocab.json")
def train_dataloader():
    # dataset = ToyDataset()
    dataset = NLPDataset(data_path, vocab)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    return dataloader


# if __name__ == '__main__':
#     loader = train_dataloader()
#     for x, y in loader:
#         print(x.shape)
#         print(y.shape)
#         break
