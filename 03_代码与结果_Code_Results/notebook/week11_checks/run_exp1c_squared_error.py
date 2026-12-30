"""PyCharm：右键 → Run。实验 1 第三步：把平方误差的六组也放进新范围，十二组一起排名。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.wider_search import main, ALL
    main(ALL, "exp1c")
