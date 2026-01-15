# AI助学·精准领航

本仓库是浙江大学 NSEP项目《"AI助学·精准领航"：大学生AI工具适用性测评与高效使用实践》的仓库。

我们是由本科生组成的项目团队，希望通过系列文章分享，帮助更多浙大学子在这个"All in AI"的时代增长认知、提高效率。

## 目录结构

```
├── 0：大语言模型的原理/
│   ├── 0：大语言模型的原理.md    # 主文章
│   ├── Transformer详解.md        # 补充章节：Transformer 架构详解
│   └── code/                      # 实验代码
│       ├── embedding_demo.py      # 词向量相似度演示
│       ├── experiments.ipynb      # 温度参数等实验
│       └── .env.example           # 环境变量模板
└── 1：基座模型与AI厂家/          
```

## 运行实验代码

### 环境准备

1. 安装依赖：
```bash
pip install openai python-dotenv numpy
```

2. 配置 API 密钥：
```bash
cd 0：大语言模型的原理/code
cp .env.example .env
# 编辑 .env 文件，填入你的 API 密钥
```

### 运行

- 词向量演示：`python embedding_demo.py`
- 实验 notebook：用 Jupyter 打开 `experiments.ipynb`

## 文章链接

- [大语言模型的原理](./0：大语言模型的原理/0：大语言模型的原理.md)
- [Transformer 详解](./0：大语言模型的原理/Transformer详解.md)

## License

MIT
