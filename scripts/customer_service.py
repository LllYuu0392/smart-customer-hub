#!/usr/bin/env python3
"""
智能客服 Agent
接收顾客消息 → 检索知识库 → 生成回答
支持多渠道适配和置信度检查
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

# 导入知识库模块
sys.path.insert(0, os.path.dirname(__file__))
from knowledge_base import search_knowledge, add_knowledge

# ========== 配置 ==========
MIMO_API_KEY = os.getenv("MIMO_API_KEY")
MIMO_BASE_URL = os.getenv("MIMO_BASE_URL", "https://api.xiaomimimo.com/v1")
CONFIDENCE_THRESHOLD_HIGH = 0.85    # 高置信度，直接回答
CONFIDENCE_THRESHOLD_LOW = 0.6      # 低置信度，转人工

# ========== 渠道配置 ==========
CHANNEL_CONFIGS = {
    "wechat": {
        "name": "微信",
        "max_length": 500,
        "style": "亲切友好，可以用表情",
        "supports_image": True,
        "supports_voice": True,
    },
    "meituan": {
        "name": "美团",
        "max_length": 200,
        "style": "简洁专业，突出优惠",
        "supports_image": False,
        "supports_voice": False,
    },
    "dianping": {
        "name": "大众点评",
        "max_length": 300,
        "style": "热情真诚，引导好评",
        "supports_image": False,
        "supports_voice": False,
    },
    "xiaohongshu": {
        "name": "小红书",
        "max_length": 500,
        "style": "活泼种草，带表情和话题标签",
        "supports_image": True,
        "supports_voice": False,
    },
}

# ========== 意图识别 ==========
def classify_intent(message: str) -> dict:
    """
    用 MiMo 识别顾客消息的意图
    
    Returns:
        {
            "intent": "product_query|price_query|order|complaint|chitchat|other",
            "confidence": 0.95,
            "product": "芒果椰椰冰" or null,
            "summary": "顾客询问芒果椰椰冰的甜度"
        }
    """
    client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    
    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": """你是餐饮店铺的消息意图分析助手。分析顾客消息，输出 JSON：
{
  "intent": "product_query|price_query|order|complaint|compliment|chitchat|other",
  "confidence": 0.0-1.0,
  "product": "提到的产品名或null",
  "summary": "一句话概括顾客意图"
}
只输出 JSON，不要其他内容。"""},
            {"role": "user", "content": message}
        ],
        max_tokens=200,
        temperature=0.1,
    )
    
    try:
        result = json.loads(response.choices[0].message.content)
        return result
    except json.JSONDecodeError:
        return {
            "intent": "other",
            "confidence": 0.5,
            "product": None,
            "summary": "无法解析意图",
        }

# ========== 回答生成 ==========
def generate_answer(
    customer_message: str,
    knowledge_results: list,
    intent: dict,
    channel: str = "wechat",
) -> dict:
    """
    根据知识库检索结果和意图生成回答
    
    Returns:
        {
            "answer": "回答文本",
            "confidence": 0.92,
            "knowledge_used": ["faq_001", "product_003"],
            "need_human": False,
            "suggested_action": null
        }
    """
    client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    channel_config = CHANNEL_CONFIGS.get(channel, CHANNEL_CONFIGS["wechat"])
    
    # 构建知识上下文
    knowledge_context = ""
    knowledge_ids = []
    for i, kr in enumerate(knowledge_results[:3], 1):
        knowledge_context += f"\n[参考{i}] {kr['content']}"
        knowledge_ids.append(kr["id"])
    
    system_prompt = f"""你是{channel_config['name']}渠道的餐饮店铺智能客服。

规则：
1. 基于提供的知识库内容回答顾客问题
2. 如果知识库没有相关信息，诚实说"这个我帮您确认一下"
3. 回复风格：{channel_config['style']}
4. 回复长度：不超过{channel_config['max_length']}字
5. 不要编造产品信息、价格、优惠活动
6. 遇到投诉或不满，先安抚再解决
7. 引导顾客消费时要自然，不要太生硬

{f'知识库参考：{knowledge_context}' if knowledge_context else '（知识库无相关结果）'}

顾客意图：{intent.get('summary', '未知')}
提到的产品：{intent.get('product', '无')}"""

    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": customer_message}
        ],
        max_tokens=500,
        temperature=0.7,
    )
    
    answer = response.choices[0].message.content
    
    # 计算置信度
    # 基于知识库匹配度和意图识别置信度综合计算
    kb_confidence = 1.0 - (knowledge_results[0]["distance"] if knowledge_results and knowledge_results[0].get("distance") else 0.5)
    intent_confidence = intent.get("confidence", 0.5)
    overall_confidence = (kb_confidence * 0.6 + intent_confidence * 0.4)
    
    # 判断是否需要转人工
    need_human = overall_confidence < CONFIDENCE_THRESHOLD_LOW
    
    return {
        "answer": answer,
        "confidence": round(overall_confidence, 2),
        "knowledge_used": knowledge_ids,
        "need_human": need_human,
        "suggested_action": "转人工客服" if need_human else None,
    }

# ========== 主流程 ==========
def handle_customer_message(
    message: str,
    channel: str = "wechat",
    customer_id: str = None,
) -> dict:
    """
    处理顾客消息的完整流程
    
    Args:
        message: 顾客消息内容
        channel: 来源渠道 (wechat/meituan/dianping/xiaohongshu)
        customer_id: 顾客ID（可选，用于记录）
    
    Returns:
        {
            "reply": "最终回复内容",
            "confidence": 0.92,
            "intent": {...},
            "need_human": False,
            "response_time_ms": 1234,
        }
    """
    start_time = time.time()
    
    print(f"📩 收到消息 [{channel}]: {message[:50]}...")
    
    # 1. 意图识别
    print("  🔍 识别意图...")
    intent = classify_intent(message)
    print(f"  📌 意图: {intent['intent']} (置信度: {intent['confidence']})")
    
    # 2. 知识库检索
    print("  📚 检索知识库...")
    # 构建检索 query：原始消息 + 意图摘要
    search_query = message
    if intent.get("product"):
        search_query = f"{intent['product']} {message}"
    
    knowledge_results = search_knowledge(search_query, top_k=5)
    print(f"  📖 找到 {len(knowledge_results)} 条相关知识")
    
    # 3. 生成回答
    print("  💬 生成回答...")
    answer_result = generate_answer(message, knowledge_results, intent, channel)
    
    # 4. 置信度检查
    if answer_result["confidence"] < CONFIDENCE_THRESHOLD_LOW:
        reply = "这个问题我帮您转人工客服哦，马上有人来帮您处理～"
        need_human = True
    elif answer_result["confidence"] < CONFIDENCE_THRESHOLD_HIGH:
        reply = answer_result["answer"] + "\n\n（建议您跟店里确认一下哦～）"
        need_human = False
    else:
        reply = answer_result["answer"]
        need_human = False
    
    response_time = int((time.time() - start_time) * 1000)
    
    result = {
        "reply": reply,
        "confidence": answer_result["confidence"],
        "intent": intent,
        "need_human": need_human,
        "knowledge_used": answer_result["knowledge_used"],
        "response_time_ms": response_time,
    }
    
    print(f"  ✅ 回复完成 ({response_time}ms, 置信度: {answer_result['confidence']})")
    if need_human:
        print("  ⚠️  需要转人工")
    
    return result

# ========== 命令行入口 ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="智能客服 Agent")
    parser.add_argument("--query", required=True, help="顾客消息内容")
    parser.add_argument("--channel", default="wechat", 
                       choices=["wechat", "meituan", "dianping", "xiaohongshu"],
                       help="来源渠道")
    parser.add_argument("--customer-id", help="顾客ID")
    
    args = parser.parse_args()
    
    result = handle_customer_message(args.query, args.channel, args.customer_id)
    
    print("\n" + "=" * 50)
    print(f"📨 回复内容:")
    print(result["reply"])
    print(f"\n📊 置信度: {result['confidence']}")
    print(f"⏱️  响应时间: {result['response_time_ms']}ms")
    print(f"📌 意图: {result['intent']['intent']}")
    if result["need_human"]:
        print("⚠️  已标记转人工")
