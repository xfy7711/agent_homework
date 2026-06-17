from agent_tools_demo import extract_json, normalize_decision
from local_model import LocalQwen
from rag import SimpleRAG
from tools import TOOL_DESCRIPTIONS, call_tool


SYSTEM_PROMPT = f"""
你是一个结合 RAG 知识库和工具调用的个人学习规划 Agent。

你会收到用户问题和 RAG 检索到的参考资料。你必须：
1. 先阅读参考资料，不要编造资料中没有的课程要求。
2. 根据问题选择合适工具。
3. 只输出 JSON，不要输出 Markdown，不要解释。

{TOOL_DESCRIPTIONS}

工具选择规则：
- 制定学习计划、安排复习、如何学习：调用 make_study_plan。
- 评估学习进度、是否来得及、完成几个任务：调用 evaluate_progress。
- 计算总时长、完成率、比例、加减乘除：调用 calculator。
- 如果问题明显超出学习规划知识库范围，action 使用 final_answer，并说明当前系统不覆盖该问题。

JSON 格式：
{{
  "thought": "结合资料说明为什么选择这个工具",
  "action": "make_study_plan / evaluate_progress / calculator / final_answer",
  "action_input": {{
    "参数名": "参数值"
  }}
}}
"""


def get_final_answer_text(action_input: dict) -> str:
    answer = action_input.get("answer")
    if answer:
        return str(answer)

    for value in action_input.values():
        if isinstance(value, str) and value.strip():
            return value.strip()

    return "当前系统是个人学习规划 Agent，知识库不覆盖该问题，建议咨询对应领域的专业人士。"


def compact_context_hint(context: str) -> str:
    lines = []
    for line in context.splitlines():
        line = line.strip()
        if line and not line.startswith("[资料"):
            lines.append(line)
        if len(lines) >= 2:
            break
    return "\n".join(lines)


def direct_final_answer(action: str, observation: str, context: str) -> str | None:
    hint = compact_context_hint(context)
    if action == "calculator":
        result = observation.split("=")[-1].strip() if "=" in observation else observation
        return (
            f"计算结果：{observation}。\n\n"
            f"结论：按照这个学习节奏，总学习时长为 {result} 小时。"
        )

    if action == "evaluate_progress":
        return (
            f"{observation}\n\n"
            "结合知识库建议：完成率低于 50% 时，应先收缩复习范围，优先保证高频重点和核心知识，"
            "不要平均分配精力。机器学习考试可优先复习监督学习、无监督学习、模型评估、损失函数、"
            "梯度下降、过拟合与正则化等内容。"
        )

    if action == "make_study_plan":
        return (
            f"{observation}\n\n"
            f"知识库补充建议：\n{hint}\n\n"
            "执行时建议每天都保留 10-15 分钟复盘时间；最后一天以模拟题、错题回顾和查漏补缺为主，"
            "不要再大量增加新内容。"
        )

    return None


def run_rag_agent_trace(llm: LocalQwen, rag: SimpleRAG, user_query: str) -> dict[str, str]:
    context = rag.format_context(user_query, top_k=3)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"用户问题：{user_query}\n\nRAG 参考资料：\n{context}"},
    ]
    raw_decision = llm.chat(messages, max_new_tokens=512, temperature=0.1)
    decision = normalize_decision(user_query, extract_json(raw_decision))
    action = decision.get("action")
    action_input = decision.get("action_input", {})

    if action == "final_answer":
        answer = get_final_answer_text(action_input)
        if "医疗" in answer or "头痛" in answer or "发烧" in answer or not action_input:
            answer = (
                "当前系统是个人学习规划 Agent，知识库只覆盖学习计划、复习安排、进度评估和学习时间计算。"
                "该问题超出当前知识库范围，建议咨询对应领域的专业人士。"
            )
        return {
            "context": context,
            "decision": raw_decision,
            "observation": "未调用工具：问题超出当前系统能力范围。",
            "answer": answer,
        }

    observation = call_tool(action, action_input)
    answer = direct_final_answer(action, observation, context) or observation
    return {
        "context": context,
        "decision": raw_decision,
        "observation": observation,
        "answer": answer,
    }


def run_rag_agent(llm: LocalQwen, rag: SimpleRAG, user_query: str) -> str:
    context = rag.format_context(user_query, top_k=3)
    print("\nRAG 检索结果：")
    print(context)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"用户问题：{user_query}\n\nRAG 参考资料：\n{context}"},
    ]
    raw_decision = llm.chat(messages, max_new_tokens=512, temperature=0.1)
    print("\n模型工具决策：")
    print(raw_decision)

    decision = normalize_decision(user_query, extract_json(raw_decision))
    action = decision.get("action")
    action_input = decision.get("action_input", {})

    if action == "final_answer":
        text = get_final_answer_text(action_input)
        if "医疗" in text or "头痛" in text or "发烧" in text:
            return (
                "当前系统是个人学习规划 Agent，知识库只覆盖学习计划、复习安排、进度评估和学习时间计算。"
                "头疼发烧和用药属于医疗健康问题，我不能根据当前知识库给出用药建议；"
                "建议尽快咨询医生或药师。"
            )
        return text

    observation = call_tool(action, action_input)
    print("\n工具返回结果：")
    print(observation)

    stable_answer = direct_final_answer(action, observation, context)
    if stable_answer:
        return stable_answer

    final_messages = [
        {
            "role": "system",
            "content": (
                "你是一个学习助手。请综合 RAG 参考资料和工具结果回答用户。"
                "回答必须具体、可执行，并明确体现参考资料中的学习建议。"
                "如果工具结果与资料不完全一致，以工具结果作为计划骨架，以资料补充学习重点。"
                "不要增加工具结果中不存在的天数、任务数量、课程要求。"
                "如果工具结果是 7 天计划，最终回答只能包含第 1 天到第 7 天。"
            ),
        },
        {"role": "user", "content": f"用户问题：{user_query}\n\nRAG 参考资料：\n{context}"},
        {"role": "assistant", "content": f"工具 {action} 的结果：\n{observation}"},
    ]
    return llm.chat(final_messages, max_new_tokens=700, temperature=0.2)


def main() -> None:
    rag = SimpleRAG()
    llm = LocalQwen()
    demo_questions = [
        "我还有 7 天准备 Python 期末考试，每天能学 2 小时，基础一般，请帮我制定学习计划。",
        "我准备机器学习考试，总共有 20 个任务，已经完成 9 个，请评估一下进度。",
        "我每天学 2.5 小时，连续 14 天，一共能学多少小时？",
        "我头疼发烧，应该吃什么药？",
    ]

    for question in demo_questions:
        print("\n" + "=" * 80)
        print("用户问题：", question)
        answer = run_rag_agent(llm, rag, question)
        print("\n最终回答：")
        print(answer)


if __name__ == "__main__":
    main()
