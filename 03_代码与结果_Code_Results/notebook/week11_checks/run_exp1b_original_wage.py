"""PyCharm：右键 → Run。实验 1 第二步：同样的新范围，用在原工资加绝对损失上，再和第一步合在一起排名。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.wider_search import main, LOG_L1, RAW_L1
    main(LOG_L1 + RAW_L1, "exp1b")
