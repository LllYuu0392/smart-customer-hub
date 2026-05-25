#!/usr/bin/env python3
"""
私域运营 Agent
管理会员标签、个性化推送、沉睡客户唤醒
"""

import json
import os
import sys
import time
from datetime import datetime, timedelta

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

# ========== 会员分群规则 ==========
SEGMENT_RULES = {
    "new_customer": {
        "name": "新客",
        "condition": "首次消费 ≤3 天",
        "strategy": "欢迎福利 + 爆款推荐",
        "push_interval_days": 1,
    },
    "active_customer": {
        "name": "活跃客",
        "condition": "7 天内有消费",
        "strategy": "新品尝鲜 + 限时活动",
        "push_interval_days": 3,
    },
    "regular_customer": {
        "name": "常客",
        "condition": "月消费 ≥4 次",
        "strategy": "VIP 专属 + 积分提醒",
        "push_interval_days": 5,
    },
    "sleeping_customer": {
        "name": "沉睡客",
        "condition": "14 天+ 未消费",
        "strategy": "唤醒优惠券",
        "push_interval_days": 7,
    },
    "churned_customer": {
        "name": "流失客",
        "condition": "30 天+ 未消费",
        "strategy": "大额挽回券",
        "push_interval_days": 14,
    },
}

# ========== 顾客画像分析 ==========
def analyze_customer_profile(customer_data: dict) -> dict:
    """
    分析顾客数据，生成画像和分群
    
    Args:
        customer_data: {
            "customer_id": "c001",
            "name": "小明",
            "first_order_date": "2026-04-15",
            "last_order_date": "2026-05-20",
            "total_orders": 8,
            "total_spent": 256.0,
            "favorite_products": ["芒果椰椰冰", "杨枝甘露"],
            "avg_order_value": 32.0,
            "tags": ["学生", "下午茶"],
        }
    
    Returns:
        {
            "segment": "active_customer",
            "segment_name": "活跃客",
            "lifetime_value": "high",
            "preferred_products": [...],
            "best_push_time": "14:00-16:00",
            "suggested_strategy": "...",
        }
    """
    today = datetime.now()
    
    # 解析日期
    first_order = datetime.strptime(customer_data["first_order_date"], "%Y-%m-%d")
    last_order = datetime.strptime(customer_data["last_order_date"], "%Y-%m-%d")
    
    days_since_first = (today - first_order).days
    days_since_last = (today - last_order).days
    monthly_orders = customer_data["total_orders"] / max(days_since_first / 30, 1)
    
    # 分群判断
    if days_since_first <= 3:
        segment = "new_customer"
    elif days_since_last <= 7:
        segment = "active_customer"
    elif monthly_orders >= 4:
        segment = "regular_customer"
    elif days_since_last <= 30:
        segment = "sleeping_customer"
    else:
        segment = "churned_customer"
    
    # 计算客户价值
    if customer_data["total_spent"] > 500:
        lifetime_value = "high"
    elif customer_data["total_spent"] > 200:
        lifetime_value = "medium"
    else:
        lifetime_value = "low"
    
    # 推荐推送时间（基于消费习惯推断）
    # 这里用简单规则，生产中可以用历史数据做更精准的分析
    if "学生" in customer_data.get("tags", []):
        best_push_time = "14:00-16:00"  # 学生下午茶时间
    elif "上班族" in customer_data.get("tags", []):
        best_push_time = "12:00-13:00"  # 午休时间
    else:
        best_push_time = "10:00-11:00"  # 默认上午
    
    return {
        "customer_id": customer_data["customer_id"],
        "name": customer_data["name"],
        "segment": segment,
        "segment_name": SEGMENT_RULES[segment]["name"],
        "lifetime_value": lifetime_value,
        "days_since_last_order": days_since_last,
        "monthly_orders": round(monthly_orders, 1),
        "preferred_products": customer_data.get("favorite_products", []),
        "best_push_time": best_push_time,
        "suggested_strategy": SEGMENT_RULES[segment]["strategy"],
    }

# ========== 个性化推送文案生成 ==========
def generate_push_message(
    customer_profile: dict,
    current_promotion: str = None,
    new_product: str = None,
) -> dict:
    """
    根据顾客画像生成个性化推送文案
    
    Args:
        customer_profile: analyze_customer_profile 的输出
        current_promotion: 当前进行中的活动（可选）
        new_product: 新品名称（可选）
    
    Returns:
        {
            "message": "推送文案",
            "coupon": "优惠券信息",
            "best_send_time": "建议发送时间",
            "channel": "建议渠道",
        }
    """
    client = OpenAI(api_key=MIMO_API_KEY, base_url=MIMO_BASE_URL)
    
    segment = customer_profile["segment"]
    segment_info = SEGMENT_RULES[segment]
    
    # 构建上下文
    context_parts = [
        f"顾客信息：{customer_profile['name']}，{segment_info['name']}，",
        f"距上次消费 {customer_profile['days_since_last_order']} 天，",
        f"月均消费 {customer_profile['monthly_orders']} 次，",
        f"喜欢的产品：{'、'.join(customer_profile['preferred_products'])}",
    ]
    
    if current_promotion:
        context_parts.append(f"当前活动：{current_promotion}")
    if new_product:
        context_parts.append(f"新品：{new_product}")
    
    context = "".join(context_parts)
    
    system_prompt = f"""你是餐饮店铺的私域运营文案助手。根据顾客画像生成个性化推送消息。

规则：
1. 文案要个性化，不要群发感
2. 语气亲切自然，像朋友推荐而不是广告
3. 包含具体的优惠或福利信息
4. 引导消费但不要太生硬
5. 控制在 80 字以内
6. 可以用 1-2 个表情

当前策略：{segment_info['strategy']}

输出 JSON：
{{
  "message": "推送文案",
  "coupon": "优惠券描述（如：8折券/满30减5/免费加料）",
  "urgency": "紧迫感描述（如：限3天/仅限今日/前50名）"
}}"""

    response = client.chat.completions.create(
        model="MiMo-V2.5-Pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context}
        ],
        max_tokens=300,
        temperature=0.8,
    )
    
    try:
        result = json.loads(response.choices[0].message.content)
    except json.JSONDecodeError:
        # 如果 JSON 解析失败，用原文作为 message
        result = {
            "message": response.choices[0].message.content,
            "coupon": "专属优惠",
            "urgency": "限时",
        }
    
    # 补充发送建议
    result["best_send_time"] = customer_profile["best_push_time"]
    result["channel"] = "wechat"  # 默认微信
    
    return result

# ========== 批量推送任务 ==========
def batch_push(customers: list, promotion: str = None, new_product: str = None) -> list:
    """
    批量生成推送任务
    
    Args:
        customers: 顾客数据列表
        promotion: 当前活动
        new_product: 新品
    
    Returns:
        推送任务列表
    """
    push_tasks = []
    
    for customer_data in customers:
        # 1. 分析顾客画像
        profile = analyze_customer_profile(customer_data)
        
        # 2. 检查是否在推送间隔内（避免骚扰）
        # 这里简化处理，生产中需要查询推送历史
        
        # 3. 生成推送文案
        push_msg = generate_push_message(profile, promotion, new_product)
        
        push_tasks.append({
            "customer_id": profile["customer_id"],
            "customer_name": profile["name"],
            "segment": profile["segment_name"],
            "message": push_msg["message"],
            "coupon": push_msg["coupon"],
            "best_send_time": push_msg["best_send_time"],
            "channel": push_msg["channel"],
        })
    
    return push_tasks

# ========== 示例数据 ==========
SAMPLE_CUSTOMERS = [
    {
        "customer_id": "c001",
        "name": "小明",
        "first_order_date": "2026-05-22",
        "last_order_date": "2026-05-23",
        "total_orders": 2,
        "total_spent": 64.0,
        "favorite_products": ["芒果椰椰冰"],
        "tags": ["学生"],
    },
    {
        "customer_id": "c002",
        "name": "阿珍",
        "first_order_date": "2026-03-10",
        "last_order_date": "2026-05-20",
        "total_orders": 12,
        "total_spent": 456.0,
        "favorite_products": ["杨枝甘露", "芒果椰椰冰", "芋泥波波"],
        "tags": ["上班族", "下午茶"],
    },
    {
        "customer_id": "c003",
        "name": "小李",
        "first_order_date": "2026-04-01",
        "last_order_date": "2026-05-05",
        "total_orders": 5,
        "total_spent": 178.0,
        "favorite_products": ["草莓大福"],
        "tags": ["学生"],
    },
]

# ========== 命令行入口 ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="私域运营 Agent")
    subparsers = parser.add_subparsers(dest="command")
    
    # analyze 子命令
    analyze_parser = subparsers.add_parser("analyze", help="分析顾客画像")
    analyze_parser.add_argument("--customer-index", type=int, default=0, 
                               help="示例顾客索引 (0-2)")
    
    # push 子命令
    push_parser = subparsers.add_parser("push", help="生成推送文案")
    push_parser.add_argument("--customer-index", type=int, default=0,
                            help="示例顾客索引 (0-2)")
    push_parser.add_argument("--promotion", help="当前活动")
    push_parser.add_argument("--new-product", help="新品名称")
    
    # batch 子命令
    batch_parser = subparsers.add_parser("batch", help="批量生成推送")
    batch_parser.add_argument("--promotion", help="当前活动")
    batch_parser.add_argument("--new-product", help="新品名称")
    
    args = parser.parse_args()
    
    if args.command == "analyze":
        customer = SAMPLE_CUSTOMERS[args.customer_index]
        profile = analyze_customer_profile(customer)
        print(json.dumps(profile, ensure_ascii=False, indent=2))
    
    elif args.command == "push":
        customer = SAMPLE_CUSTOMERS[args.customer_index]
        profile = analyze_customer_profile(customer)
        push_msg = generate_push_message(profile, args.promotion, args.new_product)
        
        print(f"\n👤 顾客: {profile['name']} ({profile['segment_name']})")
        print(f"📨 推送文案:")
        print(f"   {push_msg['message']}")
        print(f"🎁 优惠: {push_msg['coupon']}")
        print(f"⏰ 建议发送: {push_msg['best_send_time']}")
    
    elif args.command == "batch":
        tasks = batch_push(SAMPLE_CUSTOMERS, args.promotion, args.new_product)
        for task in tasks:
            print(f"\n{'='*40}")
            print(f"👤 {task['customer_name']} ({task['segment']})")
            print(f"📨 {task['message']}")
            print(f"🎁 {task['coupon']}")
            print(f"⏰ {task['best_send_time']}")
    
    else:
        parser.print_help()
