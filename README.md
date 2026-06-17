# 个人学习规划 Agent

本项目用于“大模型微调与优化”课程个人大作业，路线为：

> 方向B：Agent 工具调用  
> 技术组合：AutoDL 本地 Qwen2.5-1.5B-Instruct + Agent 工具调用 + RAG 知识库

当前阶段先完成第一步：在 AutoDL 上跑通本地模型。

## 1. AutoDL 环境建议

- GPU：RTX 4090 / A5000 / A6000 均可
- 镜像：PyTorch 2.x + CUDA 12.x
- Python：3.10 或 3.11
- 磁盘：至少 30GB，推荐 50GB

项目建议放在：

```bash
cd /root/autodl-tmp
```

## 2. 创建项目目录

```bash
cd /root/autodl-tmp
mkdir agent_homework
cd agent_homework
```

把本仓库文件上传到 `agent_homework` 目录后继续执行。

## 3. 安装依赖

```bash
pip install -U pip
pip install -r requirements.txt
```

如果安装较慢，可以使用清华源：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 4. 下载本地模型

```bash
python download_model.py
```

下载完成后，终端会输出真实模型路径。通常在：

```text
/root/autodl-tmp/models/Qwen/Qwen2.5-1.5B-Instruct
```

如果实际路径不同，后续可以用 `MODEL_PATH` 指定。

## 5. 测试本地模型

```bash
python test_local_model.py
```

如果脚本自动找不到模型路径，可以手动指定：

```bash
MODEL_PATH=/root/autodl-tmp/models/真实模型目录 python test_local_model.py
```

看到中文回答后，说明本地模型已跑通。下一步是实现 ReAct / JSON 风格的工具调用，让模型输出工具指令，再由 Python 调用学习计划工具和进度评估工具。

## 6. 测试 Agent 工具调用

本项目使用适合本地模型的 JSON/ReAct 工具调用方式：模型先输出 JSON 决策，Python 根据 `action` 字段调用真实工具，再把工具结果交给模型生成最终回答。

当前包含 3 个工具：

- `make_study_plan`：制定学习计划
- `evaluate_progress`：评估学习进度
- `calculator`：计算学习时长或完成率

运行：

```bash
python agent_tools_demo.py
```

如果看到“模型工具决策”“工具返回结果”“最终回答”三段输出，说明方向 B 的核心工具调用流程已经跑通。

## 7. 测试 RAG + Agent 工具调用

RAG 知识库文件位于：

```text
data/learning_docs.md
```

当前 RAG 模块使用本地 Markdown 文档切片，并通过轻量向量相似度检索返回 top_k=3 的参考资料。它不依赖额外下载 embedding 模型，适合先完成作业演示闭环。

运行：

```bash
python rag.py
python rag_agent_demo.py
```

`rag_agent_demo.py` 会展示：

1. RAG 检索结果
2. 模型工具决策
3. 工具返回结果
4. 最终回答

其中最后一个测试问题是边界情况：医疗用药问题不属于当前学习规划知识库，系统应拒绝编造答案。

## 8. 启动网页演示界面

启动：

```bash
export OMP_NUM_THREADS=1
python app.py
```

AutoDL 终端会显示本地访问地址：

```text
http://0.0.0.0:7860
```

在 AutoDL 实例页面找到“自定义服务/端口映射”，映射 `7860` 端口后即可在浏览器中打开。页面会展示最终回答、RAG 检索结果、模型工具决策 JSON 和工具返回结果，适合录制展示视频。

该页面使用 Python 标准库实现，不依赖 Gradio，避免 AutoDL 镜像中 Web 依赖版本冲突。

## 常见问题

### cannot import name 'StrEnum' from enum

```bash
pip uninstall -y enum34 enum
python test_local_model.py
```

### 找不到模型路径

```bash
find /root/autodl-tmp/models -name "config.json"
```

把包含 `config.json` 的目录设置为 `MODEL_PATH`。
