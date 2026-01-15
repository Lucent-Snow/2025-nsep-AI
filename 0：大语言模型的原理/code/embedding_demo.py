"""
词向量（Embedding）演示脚本

本脚本演示如何使用 OpenAI 兼容的 Embedding API 来：
1. 获取文本的向量表示
2. 计算两段文本之间的余弦相似度
3. 验证语义相近的词向量距离更近
"""

import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np

# 加载环境变量
load_dotenv()


def get_embedding(client: OpenAI, text: str, model: str = "text-embedding-v4") -> list[float]:
    """获取文本的向量表示"""
    response = client.embeddings.create(
        input=text,
        model=model
    )
    return response.data[0].embedding


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算两个向量的余弦相似度"""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    # 初始化客户端
    # 可以使用 OpenAI、DeepSeek 或其他兼容 API
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL")
    )

    # 测试词组 - 分组设计，更能体现语义关系
    words = [
        # 大学
        "浙江大学",
        "复旦大学",
        "清华大学",
        # 城市
        "杭州",
        "上海",
        "北京",
        # 水果（用明确的水果名避免歧义）
        "橙子",
        "橘子",
        "西瓜",
        # 无关词
        "火星",
        "编程",
    ]

    print("=" * 60)
    print("词向量相似度实验")
    print("=" * 60)

    # 获取所有词的向量
    embeddings = {}
    for word in words:
        print(f"正在获取 '{word}' 的向量...")
        embeddings[word] = get_embedding(client, word)

    # 特别对比几组词
    print("\n" + "=" * 60)
    print("重点对比")
    print("=" * 60)

    comparisons = [
        # 同类对比
        ("浙江大学", "复旦大学", "浙大 vs 复旦（都是大学）"),
        ("浙江大学", "清华大学", "浙大 vs 清华（都是大学）"),
        ("杭州", "上海", "杭州 vs 上海（都是城市）"),
        ("橙子", "橘子", "橙子 vs 橘子（都是柑橘类）"),
        ("橙子", "西瓜", "橙子 vs 西瓜（都是水果）"),
        "",
        # 地理关联
        ("浙江大学", "杭州", "浙大 vs 杭州（地理关联）"),
        ("复旦大学", "上海", "复旦 vs 上海（地理关联）"),
        ("清华大学", "北京", "清华 vs 北京（地理关联）"),
        "",
        # 跨类对比（应该相似度低）
        ("浙江大学", "橙子", "浙大 vs 橙子（无关）"),
        ("浙江大学", "火星", "浙大 vs 火星（无关）"),
        ("杭州", "西瓜", "杭州 vs 西瓜（无关）"),
        ("编程", "橘子", "编程 vs 橘子（无关）"),
    ]

    for item in comparisons:
        if item == "":
            print()  # 空行分隔
            continue
        word1, word2, desc = item
        sim = cosine_similarity(embeddings[word1], embeddings[word2])
        print(f"{desc}: {sim:.4f}")

    # 打印观察结论
    print("\n" + "=" * 60)
    print("观察结论")
    print("=" * 60)
    print("1. 同类词（大学-大学、城市-城市、水果-水果）相似度高")
    print("2. 地理关联的词（浙大-杭州、复旦-上海）相似度也较高")
    print("3. 语义无关的词（大学-水果、城市-火星）相似度低")
    print("4. 这证明了：词向量确实编码了语义信息")


if __name__ == "__main__":
    main()
