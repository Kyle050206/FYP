"""PyCharm：右键 → Run。实验 1 第一步：扩大调参范围，只做对数工资加绝对损失。中断后再点 Run 会接着跑。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.wider_search import main, LOG_L1
    main(LOG_L1, "exp1a")
