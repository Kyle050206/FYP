"""PyCharm：右键 → Run。实验 2b：线性模型加上九个变量的全部两两交互，由内层验证决定保留多少。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.all_interactions import main
    main()
