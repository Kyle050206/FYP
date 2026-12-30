"""PyCharm：右键 → Run。把论文的结果表和正文数字从已保存的预测里重新算一遍，不训练。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.thesis_tables import main
    main()
