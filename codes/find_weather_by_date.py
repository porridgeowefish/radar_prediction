# find_typhoon.py
import os

# ================= 配置 =================
LIST_FILE = './processed_data/train_list.txt'
# 这里填入你想寻找的特定日期或时间，比如台风登陆的日子
# 格式: YYYYMMDD (例如 20250720)
TARGET_DATES = [
    '20250824_093000',  # 假设这天有台风
    '20250924_013600',  # 桦加沙
    '20250616_053600'# 假设这天有强对流
]
# =======================================

def find_indices():
    if not os.path.exists(LIST_FILE):
        print(f"错误：找不到文件 {LIST_FILE}")
        return

    print(f"正在搜索包含 {TARGET_DATES} 的序列...")
    
    found_count = 0
    
    with open(LIST_FILE, 'r') as f:
        # enumerate 从 0 开始，正好对应 Dataset 的 index
        for idx, line in enumerate(f):
            # line 内容类似于: 20250720_120000.png, 20250720_120600.png, ...
            # 只要这一行里包含了我们要找的日期字符串
            for target in TARGET_DATES:
                if target in line:
                    # 打印出来，你可以挑选几个看起来像序列开始的时刻
                    # 比如只打印每段的第一个
                    print(f"[Index: {idx}] 包含日期: {target}")
                    print(f"   -> 序列首帧: {line.split(',')[0]}")
                    found_count += 1
                    # 为了避免刷屏，每个日期只显示前 5 个匹配项，之后跳过该行检查其他日期
                    # (这只是演示逻辑，你可以去掉 break 看所有)
                    break 

    print(f"\n搜索结束，共找到 {found_count} 个相关序列。")
    print("请记下你感兴趣的 Index ID，填入 evaluate_models.py 中。")

if __name__ == "__main__":
    find_indices()