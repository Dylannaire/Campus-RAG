import runtime
import os
import gradio as gr

from config import INDEX_FILE, api_config
from search import search


def create_demo():
    ready = INDEX_FILE.exists()
    with gr.Blocks(title="交大校园问答 · 闵行") as demo:
        gr.Markdown("# 交大校园问答　·　闵行\n"
                    "2025 年学生手册　/　2026 年本科生缓考办法　/　图书馆新生指南")
        with gr.Row():
            with gr.Column(scale=5):
                question = gr.Textbox(label="校园问题", lines=2, max_lines=5,
                                      placeholder="例如，通选课可以申请缓考吗？")
                with gr.Row():
                    submit = gr.Button("查询资料", variant="primary", scale=3)
                    reset = gr.Button("清空", scale=1)
                gr.Examples(["按2026年缓考办法，通选课能申请缓考吗？",
                             "寝室冬天可以用电热毯吗？", "借的书已经逾期，还能续借吗？",
                             "明天中午学校食堂有什么菜？"], inputs=question, label="示例问题")
            with gr.Column(scale=3):
                mode = gr.Radio([("混合排序", "hybrid"), ("语义向量", "dense"),
                                 ("关键词", "local")], label="检索方式",
                                value="hybrid" if ready else "local")
                gr.Markdown("向量索引已建立" if ready else "关键词可直接使用，其他模式需先建库。")
                api = gr.Checkbox(label="使用大模型生成回答", value=False,
                                  info="开启后会向配置的服务发送问题及最多 6 段原文。")
                gr.Markdown("已检测到 API Key" if api_config()["api_key"] else "未配置密钥，默认展示原文摘录。")
        status = gr.Markdown()
        answer = gr.Markdown()
        gr.Markdown("摘录可能缺少上下文。办理事务前，请核对适用对象、年份和主管部门最新通知。")
        evidence = gr.Markdown()
        gr.on(triggers=[submit.click, question.submit], fn=search,
              inputs=[question, mode, api], outputs=[answer, evidence, status], api_name="search")
        reset.click(lambda: ("", "", "", "", False), outputs=[question, answer, evidence, status, api])
    return demo


if __name__ == "__main__":
    create_demo().queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=int(os.getenv("SERVER_PORT", "7860")),
        inbrowser=True, share=False, theme=gr.themes.Soft(primary_hue="teal"),
    )
