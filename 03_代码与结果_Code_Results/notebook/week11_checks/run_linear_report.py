"""PyCharm：右键 → Run。线性模型的系数、共线性和残差检查。只用 21,940 条开发数据，不调参，不碰测试集。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.linear_report import main
    main(*map(int, sys.argv[1:]))
