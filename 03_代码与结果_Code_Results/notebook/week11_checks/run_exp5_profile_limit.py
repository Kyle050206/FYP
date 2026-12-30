"""PyCharm：右键 → Run。实验 5：九个变量完全相同的员工，工资差多少。只做统计，不训练。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.profile_limit import main
    main()
