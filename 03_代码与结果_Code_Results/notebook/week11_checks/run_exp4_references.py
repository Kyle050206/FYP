"""PyCharm：右键 → Run。实验 4：换五组参照员工，看 SHAP 结论变不变。需要 --name 和 --arm。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from week11_checks.launch import start

if __name__ == "__main__":
    start(__file__)
    from week11_checks.reference_check import main
    main()
