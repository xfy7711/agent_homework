import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from local_model import LocalQwen
from rag import SimpleRAG
from rag_agent_demo import run_rag_agent_trace


os.environ.setdefault("OMP_NUM_THREADS", "1")

HOST = "0.0.0.0"
PORT = 7860

rag = SimpleRAG()
llm: LocalQwen | None = None


def get_llm() -> LocalQwen:
    global llm
    if llm is None:
        llm = LocalQwen()
    return llm


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>个人学习规划 Agent</title>
  <style>
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f6f7f9;
      color: #1f2937;
    }
    header {
      background: #1f2937;
      color: white;
      padding: 22px 32px;
    }
    header h1 {
      margin: 0 0 6px;
      font-size: 24px;
      font-weight: 700;
    }
    header p {
      margin: 0;
      color: #d1d5db;
    }
    main {
      max-width: 1180px;
      margin: 0 auto;
      padding: 24px;
    }
    .panel {
      background: white;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 18px;
      margin-bottom: 16px;
    }
    label {
      display: block;
      font-weight: 700;
      margin-bottom: 8px;
    }
    textarea {
      width: 100%;
      min-height: 88px;
      box-sizing: border-box;
      resize: vertical;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 12px;
      font-size: 15px;
      line-height: 1.55;
    }
    button {
      margin-top: 12px;
      background: #2563eb;
      border: 0;
      color: white;
      border-radius: 6px;
      padding: 10px 16px;
      font-size: 15px;
      cursor: pointer;
    }
    button:disabled {
      background: #94a3b8;
      cursor: wait;
    }
    .examples {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
    }
    .examples button {
      margin-top: 0;
      background: #eef2ff;
      color: #1e3a8a;
      border: 1px solid #c7d2fe;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      line-height: 1.55;
      font-size: 14px;
    }
    .answer {
      font-size: 15px;
    }
    .muted {
      color: #64748b;
    }
    @media (max-width: 800px) {
      .grid {
        grid-template-columns: 1fr;
      }
      main {
        padding: 16px;
      }
    }
  </style>
</head>
<body>
  <header>
    <h1>个人学习规划 Agent</h1>
    <p>本地 Qwen2.5-1.5B-Instruct + RAG 知识库 + JSON 工具调用</p>
  </header>
  <main>
    <section class="panel">
      <label for="query">输入问题</label>
      <textarea id="query">我还有 7 天准备 Python 期末考试，每天能学 2 小时，基础一般，请帮我制定学习计划。</textarea>
      <button id="runBtn" onclick="ask()">生成回答</button>
      <div class="examples">
        <button onclick="setExample(0)">Python 7 天计划</button>
        <button onclick="setExample(1)">机器学习进度评估</button>
        <button onclick="setExample(2)">学习时长计算</button>
        <button onclick="setExample(3)">边界问题</button>
      </div>
    </section>

    <section class="panel">
      <label>最终回答</label>
      <pre id="answer" class="answer muted">点击“生成回答”后显示。</pre>
    </section>

    <section class="grid">
      <div class="panel">
        <label>RAG 检索结果</label>
        <pre id="context" class="muted">等待运行。</pre>
      </div>
      <div class="panel">
        <label>模型工具决策 JSON</label>
        <pre id="decision" class="muted">等待运行。</pre>
      </div>
      <div class="panel">
        <label>工具返回结果</label>
        <pre id="observation" class="muted">等待运行。</pre>
      </div>
      <div class="panel">
        <label>演示说明</label>
        <pre>页面会展示 Agent 的完整链路：先 RAG 检索，再由本地模型输出工具决策 JSON，随后 Python 调用真实工具，最后生成稳定回答。</pre>
      </div>
    </section>
  </main>

  <script>
    const examples = [
      "我还有 7 天准备 Python 期末考试，每天能学 2 小时，基础一般，请帮我制定学习计划。",
      "我准备机器学习考试，总共有 20 个任务，已经完成 9 个，请评估一下进度。",
      "我每天学 2.5 小时，连续 14 天，一共能学多少小时？",
      "我头疼发烧，应该吃什么药？"
    ];

    function setExample(index) {
      document.getElementById("query").value = examples[index];
    }

    function setText(id, text) {
      const node = document.getElementById(id);
      node.textContent = text || "";
      node.classList.remove("muted");
    }

    async function ask() {
      const btn = document.getElementById("runBtn");
      const query = document.getElementById("query").value.trim();
      if (!query) {
        setText("answer", "请输入问题。");
        return;
      }

      btn.disabled = true;
      btn.textContent = "生成中...";
      setText("answer", "正在加载模型并生成回答，第一次运行会稍慢。");
      setText("context", "等待 RAG 检索...");
      setText("decision", "等待模型决策...");
      setText("observation", "等待工具调用...");

      try {
        const response = await fetch("/api/ask", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({query})
        });
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error || "请求失败");
        }
        setText("answer", data.answer);
        setText("context", data.context);
        setText("decision", data.decision);
        setText("observation", data.observation);
      } catch (err) {
        setText("answer", "运行出错：" + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "生成回答";
      }
    }
  </script>
</body>
</html>
"""


class AgentHandler(BaseHTTPRequestHandler):
    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return

        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            query = str(payload.get("query", "")).strip()
            if not query:
                self.send_json({"error": "请输入问题。"}, status=400)
                return

            trace = run_rag_agent_trace(get_llm(), rag, query)
            self.send_json(trace)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), AgentHandler)
    print(f"Running on http://{HOST}:{PORT}")
    print("AutoDL 端口映射 7860 后，在浏览器打开映射地址即可。")
    server.serve_forever()


if __name__ == "__main__":
    main()

