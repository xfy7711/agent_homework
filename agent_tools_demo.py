import json
import re

from local_model import LocalQwen
from tools import TOOL_DESCRIPTIONS, call_tool


SYSTEM_PROMPT = f"""
你是一个个人学习规划 Agent。你必须根据用户问题决定是否调用工具。

{TOOL_DESCRIPTIONS}

你只能输出 JSON，不要输出 Markdown，不要解释。
JSON 格式如下：
{{
  "thought": "你为什么选择这个工具",
  "action": "工具名称，必须是 make_study_plan / evaluate_progress / calculator / final_answer 之一",
  "action_input": {{
    "参数名": "参数值"
  }}
}}

如果不需要工具，action 使用 final_answer，并在 action_input.answer 中写最终回答。

工具选择规则：
- 用户问“制定计划、安排复习、如何学习”时，优先调用 make_study_plan。
- 用户问“进度如何、是否来得及、完成了几个任务”时，优先调用 evaluate_progress。
- 用户问“一共多少小时、总共多久、完成率、比例、加减乘除”时，必须调用 calculator。

例子：
用户：我每天学 2.5 小时，连续 14 天，一共能学多少小时？
输出：{{"thought":"这是明确的总时长计算。","action":"calculator","action_input":{{"expression":"2.5*14"}}}}
"""


def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError(f"模型没有输出 JSON：{text}")
    return json.loads(match.group(0))


def infer_calculator_expression(user_query: str) -> str | None:
    time_match = re.search(
        r"每天(?:学习|学)?\s*(\d+(?:\.\d+)?)\s*小时.*?(?:连续|坚持)?\s*(\d+)\s*天.*?(?:一共|总共|总计|多少)",
        user_query,
    )
    if time_match:
        hours, days = time_match.groups()
        return f"{hours}*{days}"

    progress_match = re.search(
        r"(?:完成|做完|学完)\s*(\d+)\s*个?.*?(?:总共|一共|共有|有)\s*(\d+)\s*个?.*?(?:完成率|比例|百分比)",
        user_query,
    )
    if progress_match:
        completed, total = progress_match.groups()
        return f"{completed}/{total}*100"

    return None


def normalize_decision(user_query: str, decision: dict) -> dict:
    expression = infer_calculator_expression(user_query)
    if expression and decision.get("action") != "calculator":
        decision = {
            "thought": "路由校验层发现这是明确计算问题，将工具修正为 calculator。",
            "action": "calculator",
            "action_input": {"expression": expression},
        }
        print("\n工具路由校验：")
        print(json.dumps(decision, ensure_ascii=False, indent=2))
    return decision


def run_agent(llm: LocalQwen, user_query: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    raw_decision = llm.chat(messages, max_new_tokens=512, temperature=0.1)
    print("\n模型工具决策：")
    print(raw_decision)

    decision = extract_json(raw_decision)
    decision = normalize_decision(user_query, decision)
    action = decision.get("action")
    action_input = decision.get("action_input", {})

    if action == "final_answer":
        return action_input.get("answer", "我暂时无法回答这个问题。")

    observation = call_tool(action, action_input)
    print("\n工具返回结果：")
    print(observation)

    final_messages = [
        {
            "role": "system",
            "content": (
                "你是一个学习助手。请根据工具结果，用中文给用户一个清晰、可执行的最终回答。"
                "必须保留工具结果中的关键数字、结论和计划条目，不要只说笼统总结。"
            ),
        },
        {"role": "user", "content": user_query},
        {"role": "assistant", "content": f"我调用了工具 {action}，工具结果如下：\n{observation}"},
    ]
    return llm.chat(final_messages, max_new_tokens=768, temperature=0.3)


def main() -> None:
    llm = LocalQwen()
    demo_questions = [
        "我还有 7 天准备 Python 期末考试，每天能学 2 小时，基础一般，请帮我制定学习计划。",
        "我准备机器学习考试，总共有 20 个任务，已经完成 9 个，请评估一下进度。",
        "我每天学 2.5 小时，连续 14 天，一共能学多少小时？",
    ]

    for question in demo_questions:
        print("\n" + "=" * 80)
        print("用户问题：", question)
        answer = run_agent(llm, question)
        print("\n最终回答：")
        print(answer)


if __name__ == "__main__":
    main()
