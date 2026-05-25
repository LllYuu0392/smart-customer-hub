#!/usr/bin/env python3
"""
营销内容 Agent
根据知识库生成多平台营销内容，支持热点蹭取
"""

import json
import os
import sys
import time
from datetime import datetime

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

# ========== 平台配置 ==========
PLATFORM_CONFIGS = {
    "朋友圈": {
        "name": "朋友圈",
        "max_length": 100,
        "style": "简短精致，有格调",
        "format": "文字+图片",
        "emoji_count": "1-2个",
        "hashtag": False,
    },
    "小红书": {
        "name": "小红书",
        "max_length": 500,
        "style": "种草测评，真实分享感",
        "format": "图文笔记",
        "emoji_count": "3-5个",
        "hashtag": True,
    },
    "抖音": {
        "name": "抖音",
        "max_length": 300,
        "style": "口语化，有节奏感，适合口播",
        "format": "视频脚本",
        "emoji_count": "0-1个",
        "hashtag": True,
    },
    "微信群": {
        "name": "微信群",
        "max_length": 80,
        "style": "促销通知，紧迫感",
        "format": "文字+小程序",
        "emoji_count": "1-2个",
        "hashtag": False,
    },
}

# ========== 知识库查询 ==========
def get_product_info(product_name: str) -> str:
    """
    从知识库获取产品信息
    简化版：直接用 MiMo 生成产品描述
    生产中应该从 ChromaDB 查询
    """
    # 这里用示例数据，实际项目中从知识库查询
    products = {
        "芒果椰椰冰": {
            "ingredients": "新鲜芒果、椰浆、冰块、椰果",
            "taste": "清甜不腻，芒果香气浓郁，椰浆顺滑",
            "price": "18元",
            "selling_point": "夏日解暑神器，芒果控必喝",
            "calories": "约180大卡",
        },
        "杨枝甘露": {
            "ingredients": "芒果、西柚、椰浆、西米",
            "taste": "酸甜交织，层次丰富",
            "price": "22元",
            "selling_point": "经典港式甜品，用料扎实",
            "calories": "约220大卡",
        },
        "芋泥波波": {
            "ingredients": "荔浦芋头、鲜奶、珍珠",
            "taste": "芋香浓郁，珍珠Q弹",
            "price": "16元",
            "selling_point": "芋泥控的快乐，一杯管饱",
            "calories": "约250大卡",
        },
    }
    
    if product_name in products:
        p = products[product_name]
        return f"{product_name}：{p['ingredients']}，{p['taste']}，{p['price']}，{p['selling_point']}"
    return f"产品：{product_name}"

# ========== 内容生成 ==========
def generate_content(
    product_name: str,
    platform: str,
    hot_topic: str = None,
    additional_context: str = None,
) -> dict:
    """
    生成单平台营销内容
    
    Args:
        product_name: 产品名称
        platform: 目标平台（朋友圈/小红书/抖音/微信群）
        hot_topic: 热点话题（可选，用于蹭热点）
        additional_context: 额外上下文（可选）
    
    Returns:
        {
            "content": "生成的内容",
            "title": "标题（小红书/抖音用）",
            "hashtags": ["#tag1", "#tag2"],
            "image_suggestion": "配图建议",
        }
    """
    client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    
    # 获取产品信息
    product_info = get_product_info(product_name)
    
    # 平台配置
    config = PLATFORM_CONFIGS.get(platform, PLATFORM_CONFIGS["朋友圈"])
    
    # 构建 prompt
    system_prompt = f"""你是餐饮店铺的营销文案助手，擅长写{config['name']}平台的内容。

平台规则：
- 风格：{config['style']}
- 字数：不超过{config['max_length']}字
- 表情：{config['emoji_count']}
- 话题标签：{'需要' if config['hashtag'] else '不需要'}
- 格式：{config['format']}

写作要求：
1. 突出产品特色和卖点
2. 引发读者的食欲或购买欲
3. 不要用"安利""绝绝子"等过时网络用语
4. 要有真实感，像朋友推荐而不是广告
5. 如果有热点，自然结合不要太生硬

输出 JSON：
{{
  "content": "正文内容",
  "title": "标题（朋友圈和微信群可为空）",
  "hashtags": ["#标签1", "#标签2"],
  "image_suggestion": "配图建议描述"
}}"""

    user_message = f"产品信息：{product_info}"
    if hot_topic:
        user_message += f"\n热点话题：{hot_topic}"
    if additional_context:
        user_message += f"\n额外信息：{additional_context}"
    
    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        max_tokens=800,
        temperature=0.8,
    )
    
    try:
        result = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        result = {
            "content": response.choices[0].message.content,
            "title": "",
            "hashtags": [],
            "image_suggestion": "产品实拍图",
        }
    
    return result

# ========== 多平台批量生成 ==========
def generate_multi_platform(
    product_name: str,
    platforms: list = None,
    hot_topic: str = None,
) -> dict:
    """
    为多个平台生成营销内容
    
    Args:
        product_name: 产品名称
        platforms: 目标平台列表，默认全部
        hot_topic: 热点话题
    
    Returns:
        {
            "product": "产品名",
            "generated_at": "时间戳",
            "contents": {
                "朋友圈": {...},
                "小红书": {...},
                ...
            }
        }
    """
    if platforms is None:
        platforms = list(PLATFORM_CONFIGS.keys())
    
    result = {
        "product": product_name,
        "generated_at": datetime.now().isoformat(),
        "contents": {},
    }
    
    for platform in platforms:
        print(f"  ✍️  生成 {platform} 内容...")
        content = generate_content(product_name, platform, hot_topic)
        result["contents"][platform] = content
    
    return result

# ========== 热点分析 ==========
def analyze_hot_topic(topic: str) -> dict:
    """
    分析热点话题，判断是否适合蹭以及怎么蹭
    
    Args:
        topic: 热点话题描述
    
    Returns:
        {
            "topic": "热点",
            "relevance": "high/medium/low",
            "angle": "蹭热点角度",
            "suggested_products": ["适合结合的产品"],
            "caution": "注意事项",
        }
    """
    client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    
    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": """你是餐饮营销顾问。分析热点话题，判断如何结合饮品甜品做营销。

输出 JSON：
{
  "topic": "热点话题",
  "relevance": "high/medium/low（与餐饮的相关度）",
  "angle": "蹭热点的角度和切入点",
  "suggested_products": ["适合结合的产品"],
  "caution": "注意事项（避免敏感/争议）"
}"""},
            {"role": "user", "content": f"热点话题：{topic}"}
        ],
        max_tokens=300,
        temperature=0.7,
    )
    
    try:
        return json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        return {
            "topic": topic,
            "relevance": "low",
            "angle": "无法分析",
            "suggested_products": [],
            "caution": "建议人工判断",
        }

# ========== 命令行入口 ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="营销内容 Agent")
    subparsers = parser.add_subparsers(dest="command")
    
    # generate 子命令
    gen_parser = subparsers.add_parser("generate", help="生成单平台内容")
    gen_parser.add_argument("--product", required=True, help="产品名称")
    gen_parser.add_argument("--platform", required=True,
                           choices=["朋友圈", "小红书", "抖音", "微信群"],
                           help="目标平台")
    gen_parser.add_argument("--hot-topic", help="热点话题")
    
    # multi 子命令
    multi_parser = subparsers.add_parser("multi", help="多平台批量生成")
    multi_parser.add_argument("--product", required=True, help="产品名称")
    multi_parser.add_argument("--hot-topic", help="热点话题")
    
    # hot 子命令
    hot_parser = subparsers.add_parser("hot", help="分析热点话题")
    hot_parser.add_argument("--topic", required=True, help="热点话题")
    
    args = parser.parse_args()
    
    if args.command == "generate":
        content = generate_content(args.product, args.platform, args.hot_topic)
        print(f"\n📱 {args.platform} 内容：")
        print(f"{'='*40}")
        if content.get("title"):
            print(f"📌 标题：{content['title']}")
        print(f"📝 正文：\n{content['content']}")
        if content.get("hashtags"):
            print(f"🏷️  标签：{' '.join(content['hashtags'])}")
        print(f"🖼️  配图建议：{content.get('image_suggestion', '无')}")
    
    elif args.command == "multi":
        print(f"\n🎯 为 [{args.product}] 生成多平台内容...\n")
        result = generate_multi_platform(args.product, hot_topic=args.hot_topic)
        
        for platform, content in result["contents"].items():
            print(f"\n{'='*50}")
            print(f"📱 {platform}：")
            if content.get("title"):
                print(f"📌 {content['title']}")
            print(f"{content['content']}")
            if content.get("hashtags"):
                print(f"🏷️  {' '.join(content['hashtags'])}")
    
    elif args.command == "hot":
        result = analyze_hot_topic(args.topic)
        print(f"\n🔥 热点分析：{result['topic']}")
        print(f"{'='*40}")
        print(f"📊 相关度：{result['relevance']}")
        print(f"💡 角度：{result['angle']}")
        print(f"🍹 适合产品：{', '.join(result['suggested_products'])}")
        print(f"⚠️  注意：{result['caution']}")
    
    else:
        parser.print_help()
