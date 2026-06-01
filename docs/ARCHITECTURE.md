# 系统架构文档

## 整体架构

```
crawler (数据采集)
    ↓
dataset (数据集)
    ↓
training (模型训练)
    ↓
best_model (最佳模型)
    ↓
streamlit system (Web 应用)
```

系统分为三个独立模块，每个模块可独立运行和测试。

## 模块架构

### Module 1: Crawler（数据采集）

```
crawler/
├── base_crawler.py      # 抽象基类，定义爬虫接口
├── jd/crawler.py        # 京东评论爬虫 (Playwright)
├── weibo/crawler.py     # 微博评论爬虫 (Requests + BS4)
├── douban/crawler.py    # 豆瓣影评爬虫 (Requests + BS4)
├── merge_dataset.py     # 数据集合并、清洗、平衡
├── run_all.py           # 一键运行所有爬虫
└── output/              # 原始 CSV 输出
```

数据流:
```
JD API/HTML     → jd_reviews.csv      ↘
Weibo API/HTML  → weibo_comments.csv  → merge_dataset.py → dataset.csv
Douban API/HTML → douban_reviews.csv  ↗
```

### Module 2: Training（模型训练）

```
training/
├── preprocess.py        # 预处理管道
├── train_lstm.py        # LSTM 模型训练
├── train_bilstm.py      # BiLSTM 模型训练
├── train_bert.py        # BERT 模型微调
├── evaluate.py          # 模型评估
├── compare_models.py    # 模型对比
├── dataset/             # 数据集存储
│   ├── dataset.csv      # 原始数据集
│   ├── stopwords.txt    # 中文停用词表
│   └── processed/       # 预处理后的张量
└── checkpoints/         # 训练检查点
```

预处理管道:
```
dataset.csv
    → clean_text (去除特殊字符)
    → jieba 分词
    → 去除停用词
    → 标签编码 (positive=0, neutral=1, negative=2)
    → 分支:
        → LSTM/BiLSTM: build_vocab → tokenize_and_pad
        → BERT: BertTokenizer 直接分词
    → 70/20/10 分层分割
    → 保存为 .pt 张量文件
```

### Module 3: System（Web 应用）

```
system/
├── app.py               # Streamlit 主入口
├── model_loader.py      # 模型加载与推理
├── database/
│   └── db_manager.py    # SQLite 数据库管理 + AppError
├── utils/
│   ├── preprocessing.py # 推理用文本预处理
│   └── visualization.py # 图表和词云生成
└── pages/
    ├── 01_sentiment.py  # 单文本分析页面
    ├── 02_batch.py      # CSV 批量分析页面
    ├── 03_dashboard.py  # 数据统计与可视化
    └── 04_history.py    # 分析记录查询管理
```

预测工作流:
```
用户输入
    ↓
文本清洗 (system/utils/preprocessing.py)
    ↓
分词/标记化 (model_loader.py)
    ↓
BERT 模型推理
    ↓
Softmax → 预测结果
    ↓
保存到 SQLite (database/db_manager.py)
```

## 数据库设计

单一表 `analysis_records`:

```sql
CREATE TABLE analysis_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text_content TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence REAL NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

## 设计原则

1. **模块独立**: 三个模块可独立开发、测试和部署
2. **简化优先**: 课程项目，避免过度工程化
3. **正确性第一**: 优先保证功能正确，其次考虑性能
4. **无状态设计**: 不使用登录/注册/JWT 等认证机制
