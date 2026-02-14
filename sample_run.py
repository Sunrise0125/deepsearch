# dashscope_run.py
# 直接在代码中写问题并调用 DashScope 大模型

import os
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# ======================
# 在这里写你的问题
# ======================
QUESTION = "There is a well-known photography collective that was established in the early 1990s in a European country that had recently experienced major political changes. This group was inspired by an internationally renowned photographers' cooperative founded in the late 1940s by a French photographer famous for his candid and street photography. Who is the photographer who co-founded the younger collective in the early 1990s?"


# ======================
# 初始化DashScope客户端
# ======================
def init_client():
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("未检测到 DASHSCOPE_API_KEY 环境变量")

    client = OpenAI(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    return client


# ======================
# 调用模型函数
# ======================
def ask_dashscope(client, question, model="qwen3-max"):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise reasoning assistant. Answer the question directly."
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.3
        )

        answer = response.choices[0].message.content.strip()
        return answer

    except Exception as e:
        print("❌ DashScope调用失败:", e)
        return ""


# ======================
# 主函数
# ======================
def main():
    client = init_client()

    print("===== QUESTION =====")
    print(QUESTION.strip())
    print()

    answer = ask_dashscope(client, QUESTION)

    print("===== ANSWER =====")
    print(answer)


if __name__ == "__main__":
    main()
