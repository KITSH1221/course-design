# 基于 NLP 的中文情感分析系统

Chinese Sentiment Analysis System based on NLP

## 项目简介

本项目实现了一个完整的中文情感分析系统，支持对中文文本进行积极、中性、消极三种情感类别的分类。系统包含数据采集、模型训练和 Web 应用三个独立模块。

## 功能特性

- **单文本分析**: 输入中文文本，实时获取情感分析结果和置信度
- **批量分析**: 上传 CSV 文件，批量处理多条文本
- **统计仪表盘**: 可视化展示情感分布、词云和趋势图
- **历史记录**: 查询、筛选、导出和删除分析记录
- **多模型支持**: BERT、BiLSTM、LSTM 三种模型可选

## 技术栈

| 类别 | 技术 |
|------|------|
| 编程语言 | Python 3.11+ |
| 深度学习 | PyTorch |
| 预训练模型 | BERT-base-Chinese |
| 前端框架 | Streamlit |
| 数据库 | SQLite |
| 可视化 | Plotly, WordCloud, Matplotlib |
| 爬虫 | Playwright, Requests, BeautifulSoup4 |
| NLP 工具 | jieba, transformers, scikit-learn |

## 项目结构

```
ChineseSentimentAnalysis/
├── crawler/            # 数据采集模块
│   ├── jd/             # 京东评论爬虫
│   ├── weibo/          # 微博评论爬虫
│   ├── douban/         # 豆瓣影评爬虫
│   ├── output/         # 爬虫输出目录
│   ├── merge_dataset.py
│   └── run_all.py
├── training/           # 模型训练模块
│   ├── dataset/        # 数据集和停用词
│   ├── checkpoints/    # 训练检查点
│   ├── preprocess.py   # 预处理管道
│   ├── train_lstm.py
│   ├── train_bilstm.py
│   ├── train_bert.py
│   ├── evaluate.py
│   └── compare_models.py
├── system/             # Streamlit 应用
│   ├── app.py          # 主入口
│   ├── model_loader.py # 模型加载与推理
│   ├── database/       # 数据库管理
│   ├── utils/          # 工具函数
│   └── pages/          # 页面模块
├── saved_models/       # 训练好的模型
├── docs/               # 项目文档
├── database.db         # SQLite 数据库
└── requirements.txt    # Python 依赖
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

安装 Playwright 浏览器驱动：

```bash
playwright install chromium
```

### 2. 数据采集

```bash
cd crawler
python run_all.py
```

如果爬虫不可用，系统会自动生成演示数据集。

### 3. 数据预处理

```bash
cd training
python preprocess.py
```

### 4. 模型训练

```bash
# 训练 LSTM（基线模型）
python train_lstm.py

# 训练 BiLSTM（对比模型）
python train_bilstm.py

# 微调 BERT（部署模型）
python train_bert.py
```

### 5. 模型评估

```bash
python evaluate.py --model_type bert
python compare_models.py
```

### 6. 启动 Web 应用

```bash
cd system
streamlit run app.py
```

访问 http://localhost:8501 使用系统。

## 情感类别

| 类别 | 英文 | 说明 |
|------|------|------|
| 积极 | Positive | 正面、满意的情感 |
| 中性 | Neutral | 中立、客观的表述 |
| 消极 | Negative | 负面、不满的情感 |

## 注意事项

- BERT 模型首次加载需下载预训练权重（约 400MB）
- 建议使用 GPU 进行模型训练，CPU 也可运行但速度较慢
- 爬虫模块依赖目标网站的 HTML 结构，可能会因网站改版失效
