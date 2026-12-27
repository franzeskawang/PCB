"""跨平台繁體中文字型設定工具（`core/plot_utils.py`）。

======================================================================
【檔案職責】
確保所有訓練曲線、F1 Sweep 曲線、混淆矩陣與視覺化預覽圖在以下環境皆能正確渲染繁體中文，
絕不出現方框亂碼（`□□□`）：
- Google Colab / Kaggle / Linux：自動偵測並註冊 `Noto Sans CJK` / `Noto Sans TC` 字型檔。
- Windows 本機：自動選用系統內建 `Microsoft JhengHei`（微軟正黑體）或 `MingLiU`。
- macOS：自動選用 `PingFang TC` / `Heiti TC`。
- 同時提供 `load_pil_font(size)` 供 Pillow 標註框繪字使用。

【相依關係】
- 上游依賴：標準庫 + 選用 `matplotlib` / `PIL`。
- 下游被誰呼叫：`core/evaluator.py`、`models/rfdetr_6cls_finetune/train.py`（及留存之 `models/rfdetr_5cls_finetune/train.py`）、預覽腳本與各平台 `.ipynb`。
======================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def configure_cjk_font() -> str | None:
    """設定 matplotlib 繁體中文字型與負號顯示，回傳實際套用的字型名稱（若無則回傳 None）。"""
    try:
        import matplotlib.font_manager as fm
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    # 1. Linux / Google Colab / Kaggle 掃描已安裝之 Noto Sans CJK / TC 字型
    font_dirs = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
    ]
    for root in font_dirs:
        if not root.exists():
            continue
        for pattern in (
            "**/*NotoSansCJK*.ttc",
            "**/*NotoSansCJK*.otf",
            "**/*NotoSansTC*.ttf",
            "**/*NotoSansTC*.otf",
        ):
            for fp in sorted(root.glob(pattern)):
                try:
                    fm.fontManager.addfont(str(fp))
                except Exception:
                    pass

    available_names = {f.name for f in fm.fontManager.ttflist}
    # 依繁體中文優先順序挑選字型（涵蓋 Colab Linux / Windows / macOS）
    priority_prefixes = (
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "Noto Sans CJK JP",
        "Noto Sans CJK",
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "PingFang TC",
        "Heiti TC",
        "WenQuanYi Zen Hei",
        "SimHei",
    )

    matched: list[str] = []
    for pref in priority_prefixes:
        for name in sorted(available_names):
            if name == pref or name.startswith(pref):
                if name not in matched:
                    matched.append(name)

    plt.rcParams["axes.unicode_minus"] = False
    if matched:
        plt.rcParams["font.sans-serif"] = matched + ["DejaVu Sans"]
        return matched[0]
    return None


def load_pil_font(size: int = 14) -> Any:
    """載入支援繁體中文或清晰英數的 Pillow TrueType 字型（找不到時安全退回預設字型）。"""
    from PIL import ImageFont

    candidates = [
        # Linux / Colab 繁體中文 Noto CJK
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        # Windows 繁體中文微軟正黑體
        "C:/Windows/Fonts/msjhbd.ttc",
        "C:/Windows/Fonts/msjh.ttc",
        # 清晰英數備援
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()
