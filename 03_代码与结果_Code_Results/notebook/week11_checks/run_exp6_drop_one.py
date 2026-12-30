"""PyCharm：右键 → Run。实验 6：每次去掉一个变量重新训练，看误差增加多少。需要 --name 和 --arm。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.drop_one import main
    main()
