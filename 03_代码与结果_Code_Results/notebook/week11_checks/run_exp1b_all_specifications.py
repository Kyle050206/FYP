"""PyCharm：右键 → Run。实验 1 第二步：把扩大后的范围用到全部 12 种树模型组合。只有第一步的结论要求更换时才跑。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.wider_search import main, ALL
    main(ALL, "exp1b")
