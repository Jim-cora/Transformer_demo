# transformer for text emotion with 2 classification

## 1. 数据集
数据集自生产40k条中文文本，分为2类，正面和负面情绪。

## 2. 模型结构
模型结构为Transformer 经典编码器结构，在pytorch的最简单实现。

## 3. 模型训练
生成数据集后可以使用以下命令进行训练：
```shell
python train.py # .train()
```

## 4. 模型测试
训练完成后，可以使用以下命令进行终端预测：
```shell
python train.py # .demo2()
```

## 5. 模型评估
训练完成后，可以使用以下命令进行评估：
```shell
python train.py # .infer()
```
