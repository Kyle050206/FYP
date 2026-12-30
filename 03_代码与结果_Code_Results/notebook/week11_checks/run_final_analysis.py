"""PyCharm：右键 → Run。用最后选定的设置重做误差分析和图（Week 10 的原程序，新的输出文件夹）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.final_analysis import main
    main()
