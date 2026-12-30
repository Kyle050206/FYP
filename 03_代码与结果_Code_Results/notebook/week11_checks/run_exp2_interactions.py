"""PyCharm：右键 → Run。实验 2：带交互项的线性模型。只用开发数据，几分钟内完成。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.linear_interactions import main
    main()
