import argparse
import os
import re

import numpy as np
import pandas as pd


def _parse_episode_range_to_mid(s):
    """Parse strings like '1-10' or '11-20' into a numeric x value (midpoint)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    text = str(s).strip()
    m = re.match(r"^\s*(\d+)\s*[-~—–]\s*(\d+)\s*$", text)
    if m:
        a = float(m.group(1))
        b = float(m.group(2))
        return (a + b) / 2.0
    # fallback: try direct number
    try:
        return float(text)
    except Exception:
        return np.nan


def main():
    parser = argparse.ArgumentParser(description="Plot reward curve from Excel records")
    parser.add_argument(
        "--excel",
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "proposed 奖励-episode区间.xlsx"),
        help="Path to the Excel file",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "reward_curve.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show an interactive window (may not work on headless machines)",
    )
    parser.add_argument(
        "--sheet",
        default=None,
        help="Optional sheet name/index to read (default: first sheet)",
    )
    args = parser.parse_args()

    df = pd.read_excel(args.excel, sheet_name=args.sheet)
    # Some pandas versions return an OrderedDict when sheet_name=None.
    if isinstance(df, dict):
        # take the first sheet
        df = next(iter(df.values()))

    # Expected columns from your file:
    # ['序号', 'episode 区间', 'Adversary 平均奖励']
    # Be tolerant to small naming differences.
    col_episode = None
    for c in df.columns:
        if str(c).strip() in ["episode 区间", "episode区间", "episode", "Episode", "episodes"]:
            col_episode = c
            break
    if col_episode is None:
        # fallback: use second column
        col_episode = df.columns[1]

    col_reward = None
    for c in df.columns:
        if "奖励" in str(c) or "reward" in str(c).lower():
            col_reward = c
            break
    if col_reward is None:
        # fallback: use third column
        col_reward = df.columns[2]

    x_mid = np.asarray(df[col_episode].apply(_parse_episode_range_to_mid).values, dtype=float)
    y = np.asarray(pd.to_numeric(df[col_reward], errors="coerce").values, dtype=float)

    # Drop rows with missing values
    mask = np.isfinite(x_mid) & np.isfinite(y)
    x_mid = x_mid[mask]
    y = y[mask]

    # Plot
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 4.5), dpi=150)
    plt.plot(x_mid, y, linewidth=1.2)
    plt.title("Adversary Reward vs Episode (recorded every 10 episodes)")
    plt.xlabel("Episode (range midpoint)")
    plt.ylabel(str(col_reward))
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    plt.savefig(args.out)
    print("Saved plot to: {}".format(args.out))

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
