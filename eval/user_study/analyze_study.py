"""Analyze the user study"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).parent
QUESTION = re.compile(r"^(P\d\d)\s+(recog|pixel|color)\b", re.I)


def main():
    key = pd.read_csv(HERE / "answer_key.csv").set_index("code")
    resp = pd.read_csv(HERE / "responses.csv")
    rows = []
    for col in resp.columns:
        m = QUESTION.match(str(col).strip())
        if not m:
            continue
        code, q = m.group(1).upper(), m.group(2).lower()
        for ans in resp[col].dropna().astype(str).str.strip().str.upper():
            if ans in ("A", "B"):
                rows.append({"code": code, "question": q, "winner": key.loc[code, ans]})
    df = pd.DataFrame(rows)
    if df.empty:
        print("No answers found - check the question names start with e.g. 'P01 recog'.")
        return
    models = sorted(set(key.A) | set(key.B))
    out = []
    for q, g in df.groupby("question"):
        n = len(g)
        for model in models:
            k = int((g.winner == model).sum())
            out.append({"question": q, "model": model, "wins": k, "votes": n, "win_rate": k / n,
                        "binomial_p": binomtest(k, n).pvalue})
    out = pd.DataFrame(out)
    raters = len(resp)
    print(f"{raters} raters, {len(df)} answers\n")
    print(out.round(3).to_string(index=False))
    res = Path(__file__).resolve().parents[2] / "results"
    res.mkdir(exist_ok=True)
    out.assign(raters=raters).to_csv(res / "user_study.csv", index=False)


if __name__ == "__main__":
    main()
