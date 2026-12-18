"""Run an ephemeral local web demo and exercise the Gradio event queue."""
import runtime
from app import create_demo
from gradio_client import Client
from config import INDEX_FILE, REFUSAL


def main():
    demo = create_demo()
    try:
        _, url, _ = demo.launch(prevent_thread_lock=True, share=False, server_name="127.0.0.1")
        client = Client(url, verbose=False)
        modes = ["local", "dense", "hybrid"] if INDEX_FILE.exists() else ["local"]
        for mode in modes:
            answer, evidence, status = client.predict(
                "按2026年缓考办法，通选课能申请缓考吗？", mode, False, api_name="/search")
            print(mode, status, answer)
            assert "不可申请缓考" in answer and "jwc.sjtu.edu.cn" in evidence
        for q, expected in [("寝室冬天可以用电热毯吗？", "电热毯"), ("借的书已经逾期，还能续借吗？", "不能办理续借")]:
            answer, _, _ = client.predict(q, modes[-1], False, api_name="/search")
            print(answer)
            assert expected in answer
        answer, evidence, _ = client.predict("明天中午学校食堂有什么菜？", "local", False, api_name="/search")
        assert REFUSAL in answer and not evidence
    finally:
        demo.close()


if __name__ == "__main__":
    main()
