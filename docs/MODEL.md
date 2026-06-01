# 模型文档

## 模型概览

| 模型 | 类型 | 用途 | 参数量 |
|------|------|------|--------|
| LSTM | 单向 LSTM | 基线模型 | ~2M |
| BiLSTM | 双向 LSTM | 对比模型 | ~3M |
| BERT | Transformer | 部署模型 | ~102M |

## LSTM 模型

### 架构

```
Embedding(300d) → LSTM(256d, 2层) → Dropout(0.5) → Linear(256→3)
```

### 超参数

| 参数 | 值 |
|------|-----|
| Embedding 维度 | 300 |
| 隐藏层维度 | 256 |
| LSTM 层数 | 2 |
| Dropout | 0.5 |
| 最大序列长度 | 128 |
| 批大小 | 64 |
| 学习率 | 2e-4 |
| 权重衰减 | 1e-5 |
| 梯度裁剪 | 1.0 |
| 早停耐心 | 5 |

## BiLSTM 模型

### 架构

```
Embedding(300d) → BiLSTM(256d, 2层) → Dropout(0.5) → Linear(512→3)
```

与 LSTM 的主要区别:
- LSTM 层 `bidirectional=True`
- 全连接层输入维度为 `hidden_dim * 2` (512)
- 使用最后前向和后向隐藏状态的拼接

### 超参数

| 参数 | 值 |
|------|-----|
| 其他参数 | 同 LSTM |

## BERT 模型

### 架构

```
bert-base-chinese → Dropout → Linear(768→3)
```

使用 HuggingFace 的 `bert-base-chinese` 预训练模型。

### 超参数

| 参数 | 值 |
|------|-----|
| 预训练模型 | bert-base-chinese |
| 最大序列长度 | 128 |
| 批大小 | 16 |
| 学习率 | 2e-5 |
| 权重衰减 | 0.01 |
| 预热步数 | 10% × 总步数 |
| 训练轮数 | 5 |
| 早停耐心 | 3 |

## 训练配置 (所有模型)

| 配置项 | 值 |
|--------|-----|
| 损失函数 | CrossEntropyLoss |
| 优化器 | AdamW |
| 学习率调度 | LSTM/BiLSTM: ReduceLROnPlateau; BERT: Linear Warmup |
| 早停 | 基于验证损失 |
| 梯度裁剪 | max_norm=1.0 |
| 类别数 | 3 (positive, neutral, negative) |

## 预期性能

| 模型 | 准确率 | F1 | 训练时间 (GPU) |
|------|--------|-----|----------------|
| LSTM | ~65-75% | ~0.65-0.75 | ~10 min |
| BiLSTM | ~70-80% | ~0.70-0.80 | ~15 min |
| BERT | ~85-92% | ~0.85-0.92 | ~30 min |

实际性能取决于数据集质量和数量。

## 模型保存格式

### LSTM/BiLSTM

```python
checkpoint = {
    'model_state_dict': model.state_dict(),
    'vocab': vocab_dict,
    'config': {vocab_size, embedding_dim, hidden_dim, ...},
    'label_map': {0: 'positive', 1: 'neutral', 2: 'negative'},
}
torch.save(checkpoint, 'saved_models/lstm/model.pt')
```

### BERT

```python
model.save_pretrained('saved_models/bert/')
tokenizer.save_pretrained('saved_models/bert/')
```
