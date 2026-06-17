import ast
import operator
from typing import Any


def make_study_plan(goal: str, days: int, hours_per_day: float, level: str = "一般") -> str:
    days = max(1, int(days))
    hours_per_day = max(0.5, float(hours_per_day))

    phases = [
        "梳理知识框架，明确考试或项目要求",
        "集中学习核心知识点，并完成基础练习",
        "针对薄弱点做专项训练，整理错题和笔记",
        "完成综合练习或模拟任务，形成最终复习清单",
    ]

    lines = [
        f"学习目标：{goal}",
        f"当前基础：{level}",
        f"总周期：{days} 天，每天约 {hours_per_day:g} 小时",
        "每日计划：",
    ]

    for day in range(1, days + 1):
        phase = phases[min((day - 1) * len(phases) // days, len(phases) - 1)]
        lines.append(
            f"第 {day} 天：{phase}；安排 {hours_per_day:g} 小时，"
            "包含学习、练习、复盘三部分。"
        )

    return "\n".join(lines)


def evaluate_progress(goal: str, completed_tasks: int, total_tasks: int) -> str:
    total_tasks = max(1, int(total_tasks))
    completed_tasks = max(0, min(int(completed_tasks), total_tasks))
    ratio = completed_tasks / total_tasks

    if ratio >= 0.8:
        status = "进度良好，可以进入综合训练和查漏补缺。"
    elif ratio >= 0.5:
        status = "进度中等，需要优先处理未完成的核心任务。"
    else:
        status = "进度偏慢，建议减少非核心内容，先保住高频重点。"

    return (
        f"目标：{goal}\n"
        f"已完成：{completed_tasks}/{total_tasks}，完成率 {ratio:.0%}\n"
        f"评估：{status}"
    )


def calculator(expression: str) -> str:
    allowed_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_ops:
            return allowed_ops[type(node.op)](eval_node(node.operand))
        raise ValueError("只支持数字四则运算表达式")

    tree = ast.parse(expression, mode="eval")
    result = eval_node(tree)
    return f"{expression} = {result:g}"


TOOLS = {
    "make_study_plan": make_study_plan,
    "evaluate_progress": evaluate_progress,
    "calculator": calculator,
}


TOOL_DESCRIPTIONS = """
可用工具：
1. make_study_plan(goal, days, hours_per_day, level)
   用途：当用户要求制定学习计划、复习安排、备考规划时调用。
2. evaluate_progress(goal, completed_tasks, total_tasks)
   用途：当用户要求评估学习进度、判断是否来得及、分析完成率时调用。
3. calculator(expression)
   用途：当用户的问题包含明确数学计算、时间总量计算、完成率计算时调用。
"""


def call_tool(action: str, action_input: dict[str, Any]) -> str:
    if action not in TOOLS:
        raise ValueError(f"未知工具：{action}")
    return TOOLS[action](**action_input)

