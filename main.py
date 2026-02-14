# main.py
import os
from agent import run_agent

if __name__ == "__main__":
    # example question (replace with actual test input)
    question = "一家位于华中地区大型农业示范区的种子公司，曾卷入一场知识产权纠纷，该案件后来被某省级法院作为典型案例公布。这场纠纷的核心是一种在21世纪10年代末推出的作物新品种，其亲本是两个曾分别在不同区域广泛种植的品种。该新品种也曾被用于一项专利研究，以验证其对某种土壤胁迫的耐受性标记。此作物是一种主要的粮食作物，其不同播种季节的类型分化与某个基因的拷贝数变异有关，并且它的副产品可用于生产一种常见的增味剂。请问这是什么作物？"
    result = run_agent(question, n_paths=3)
    print("\n===== FINAL ANSWER =====")
    print(result.get("final_answer"))
    print("\n===== DEBUG: Answers per path =====")
    for i,a in enumerate(result.get("answers",[])):
        print(f"Path {i+1}:", a)
