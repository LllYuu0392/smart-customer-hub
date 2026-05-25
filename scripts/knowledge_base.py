#!/usr/bin/env python3
"""
知识库构建和管理模块
使用 ChromaDB 做向量存储，MiMo-V2.5-Pro 生成 embedding
"""

import json
import os
import sys
import time
from datetime import datetime

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    print("请先安装 chromadb: pip install chromadb")
    sys.exit(1)

try:
    from openai import OpenAI
except ImportError:
    print("请先安装 openai: pip install openai")
    sys.exit(1)

from dotenv import load_dotenv

load_dotenv()

# ========== 配置 ==========
MIMO_API_KEY = os.getenv("MIMO_API_KEY")
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "knowledge_base"

# ========== 初始化客户端 ==========
def get_mimo_client():
    """初始化 MiMo API 客户端"""
    return OpenAI(
        api_key=MIMO_API_KEY,
        base_url=MIMO_BASE_URL,
    )

def get_chroma_client():
    """初始化 ChromaDB 客户端（持久化存储）"""
    return chromadb.Client(Settings(
        chroma_db_impl="duckdb+parquet",
        persist_directory=CHROMA_PERSIST_DIR,
        anonymized_telemetry=False,
    ))

# ========== Embedding 生成 ==========
def generate_embedding(text: str) -> list:
    """
    用 MiMo-V2.5-Pro 生成文本的语义向量
    注意：如果 MiMo 不支持 embedding 端点，可以用 sentence-transformers 替代
    这里用文本相似度的方式做近似 embedding
    """
    client = get_mimo_client()
    # 使用 MiMo 的 chat 端点生成摘要作为特征
    # 实际生产中建议用专门的 embedding 模型如 BGE-M3
    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": "请用一句话概括以下内容的核心语义，不超过50字："},
            {"role": "user", "content": text}
        ],
        max_tokens=100,
        temperature=0.1,
    )
    summary = response.choices[0].message.content
    # 将摘要转为简单的数值向量（生产环境用真正的 embedding 模型）
    # 这里用 hash 方式生成固定维度的向量用于演示
    import hashlib
    hash_obj = hashlib.sha256(summary.encode())
    hash_bytes = hash_obj.digest()
    # 转为 256 维的浮点向量
    vector = [float(b) / 255.0 for b in hash_bytes]
    return vector

# ========== 知识库操作 ==========
def build_knowledge_base(input_file: str):
    """
    从 JSON 文件构建知识库
    
    输入文件格式：
    [
        {
            "id": "faq_001",
            "content": "Q: xxx A: xxx",
            "category": "faq",
            "tags": ["tag1", "tag2"]
        },
        ...
    ]
    """
    print(f"📖 读取知识库数据: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        knowledge_items = json.load(f)
    
    print(f"📊 共 {len(knowledge_items)} 条知识")
    
    # 初始化 ChromaDB
    client = get_chroma_client()
    
    # 删除旧集合（如果存在）
    try:
        client.delete_collection(COLLECTION_NAME)
        print("🗑️  已清除旧知识库")
    except Exception:
        pass
    
    # 创建新集合
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "餐饮私域运营知识库"}
    )
    
    # 批量添加知识
    batch_size = 50
    for i in range(0, len(knowledge_items), batch_size):
        batch = knowledge_items[i:i + batch_size]
        
        ids = []
        documents = []
        metadatas = []
        
        for item in batch:
            ids.append(item["id"])
            documents.append(item["content"])
            metadatas.append({
                "category": item.get("category", "general"),
                "tags": ",".join(item.get("tags", [])),
                "created_at": datetime.now().isoformat(),
                "hit_count": 0,
            })
        
        # ChromaDB 会自动用内置 embedding 模型生成向量
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        
        print(f"  ✅ 已添加 {min(i + batch_size, len(knowledge_items))}/{len(knowledge_items)} 条")
    
    # 持久化
    client.persist()
    print(f"\n🎉 知识库构建完成！存储路径: {CHROMA_PERSIST_DIR}")
    print(f"   共 {collection.count()} 条知识")

def search_knowledge(query: str, top_k: int = 5, category: str = None):
    """
    检索知识库
    
    Args:
        query: 查询文本
        top_k: 返回数量
        category: 可选，按分类过滤
    
    Returns:
        检索结果列表
    """
    client = get_chroma_client()
    collection = client.get_collection(COLLECTION_NAME)
    
    # 构建查询参数
    query_params = {
        "query_texts": [query],
        "n_results": top_k,
    }
    
    # 可选的分类过滤
    if category:
        query_params["where"] = {"category": category}
    
    results = collection.query(**query_params)
    
    # 整理结果
    search_results = []
    for i in range(len(results["ids"][0])):
        search_results.append({
            "id": results["ids"][0][i],
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i] if results["distances"] else None,
        })
        
        # 更新命中次数
        collection.update(
            ids=[results["ids"][0][i]],
            metadatas=[{
                **results["metadatas"][0][i],
                "hit_count": results["metadatas"][0][i].get("hit_count", 0) + 1,
            }]
        )
    
    return search_results

def add_knowledge(item_id: str, content: str, category: str = "general", tags: list = None):
    """
    添加单条知识
    
    用于客服场景中自动积累：人工回答了知识库没有的问题时自动写入
    """
    client = get_chroma_client()
    collection = client.get_collection(COLLECTION_NAME)
    
    collection.add(
        ids=[item_id],
        documents=[content],
        metadatas=[{
            "category": category,
            "tags": ",".join(tags or []),
            "created_at": datetime.now().isoformat(),
            "hit_count": 0,
            "source": "auto积累",
        }],
    )
    
    client.persist()
    print(f"✅ 已添加知识: {item_id}")

def get_stats():
    """获取知识库统计信息"""
    client = get_chroma_client()
    collection = client.get_collection(COLLECTION_NAME)
    
    total = collection.count()
    
    # 获取所有 metadata 来统计分类
    all_data = collection.get()
    categories = {}
    for meta in all_data["metadatas"]:
        cat = meta.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"📊 知识库统计")
    print(f"   总条数: {total}")
    print(f"   分类分布:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"     - {cat}: {count} 条")

# ========== 命令行入口 ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="知识库管理工具")
    subparsers = parser.add_subparsers(dest="command")
    
    # build 子命令
    build_parser = subparsers.add_parser("build", help="从 JSON 文件构建知识库")
    build_parser.add_argument("--input", required=True, help="输入 JSON 文件路径")
    
    # search 子命令
    search_parser = subparsers.add_parser("search", help="检索知识库")
    search_parser.add_argument("--query", required=True, help="查询文本")
    search_parser.add_argument("--top-k", type=int, default=5, help="返回数量")
    search_parser.add_argument("--category", help="按分类过滤")
    
    # add 子命令
    add_parser = subparsers.add_parser("add", help="添加单条知识")
    add_parser.add_argument("--id", required=True, help="知识 ID")
    add_parser.add_argument("--content", required=True, help="知识内容")
    add_parser.add_argument("--category", default="general", help="分类")
    add_parser.add_argument("--tags", nargs="*", help="标签列表")
    
    # stats 子命令
    subparsers.add_parser("stats", help="查看知识库统计")
    
    args = parser.parse_args()
    
    if args.command == "build":
        build_knowledge_base(args.input)
    elif args.command == "search":
        results = search_knowledge(args.query, args.top_k, args.category)
        for r in results:
            print(f"\n[{r['id']}] (距离: {r['distance']:.4f})")
            print(f"  {r['content'][:200]}")
    elif args.command == "add":
        add_knowledge(args.id, args.content, args.category, args.tags)
    elif args.command == "stats":
        get_stats()
    else:
        parser.print_help()
