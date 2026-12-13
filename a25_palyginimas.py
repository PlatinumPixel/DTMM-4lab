# -*- coding: utf-8 -*-
"""
DTMM 4 laboratorinis darbas: kNN ir atsitiktinio miško (RF) palyginimas.

Skriptas nieko nemoko iš naujo: jis skaito jau sugeneruotus abiejų metodų
rezultatus (tas pats padalijimas, tos pačios CV dalys, ta pati testavimo imtis)
ir sudaro bendras lenteles, porinius palyginimus, klaidų analizę ir grafikus.

Paleidimas (po a25_klasifikavimas.py --metodai knn ir --metodai rf):
    python a25_palyginimas.py --knn rezultatai_kNN --rf rezultatai_RF \
        --isvestis rezultatai_palyginimas
"""
import argparse
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, auc, confusion_matrix,
                             f1_score, precision_recall_curve, roc_curve)

SEKLA = 42
BOOT = 5000
CSV = dict(index=False, encoding="utf-8-sig", float_format="%.6g")


def skaityti(katalogas, raktas, pav):
    k = Path(katalogas)
    return {
        "pav": pav,
        "suv": pd.read_csv(k / "6_suvestine.csv", encoding="utf-8-sig"),
        "klasiu": pd.read_csv(k / "6_klasiu_rodikliai.csv", encoding="utf-8-sig"),
        "auc": pd.read_csv(k / "6_auc.csv", encoding="utf-8-sig"),
        "cv": pd.read_csv(k / "6_cv_dalimis.csv", encoding="utf-8-sig"),
        "prog": pd.read_csv(k / f"5_{raktas}_testo_prognozes.csv", encoding="utf-8-sig"),
        "klaidos": pd.read_csv(k / f"5_{raktas}_klaidos.csv", encoding="utf-8-sig"),
        "indeksai": pd.read_csv(k / "2_indeksai.csv", encoding="utf-8-sig"),
    }


def mcnemar_tikslus(b, c):
    """Dvipusis tikslusis McNemar testas (binominis, p = 0,5)."""
    n = b + c
    if n == 0:
        return 1.0
    p = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def issaugoti(fig, kelias):
    fig.tight_layout()
    fig.savefig(kelias, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knn", default="rezultatai_kNN")
    ap.add_argument("--rf", default="rezultatai_RF")
    ap.add_argument("--isvestis", default="rezultatai_palyginimas")
    args = ap.parse_args()
    out = Path(args.isvestis)
    out.mkdir(parents=True, exist_ok=True)

    A = skaityti(args.knn, "knn", "kNN")
    B = skaityti(args.rf, "rf", "Atsitiktinis miškas")
    pav_a, pav_b = A["pav"], B["pav"]

    # Protokolo patikra: tie patys indeksai, CV dalys ir testo objektai
    assert A["indeksai"].equals(B["indeksai"]), "Skiriasi mokymo / testo indeksai arba CV dalys"
    pa = A["prog"].set_index("id")
    pb = B["prog"].set_index("id").loc[pa.index]
    assert (pa["tikra"] == pb["tikra"]).all()
    y = pa["tikra"].to_numpy()
    klases = sorted(np.unique(y))

    # 1. Bendra suvestinė (pagal užduoties lentelės formą)
    suv = pd.concat([A["suv"], B["suv"]], ignore_index=True)
    suv.to_csv(out / "1_suvestine.csv", **CSV)

    # 2. Klasių rodikliai greta (parinkti modeliai)
    kl = pd.concat([A["klasiu"], B["klasiu"]])
    kl = kl[kl["variantas"] == "parinktas"]
    au = pd.concat([A["auc"], B["auc"]])
    kl = kl.merge(au[["metodas", "klase", "ROC_AUC", "PR_AUC"]], on=["metodas", "klase"])
    kl.to_csv(out / "2_klasiu_rodikliai.csv", **CSV)

    # 3. Porinis CV palyginimas (tos pačios dalys -> skirtumai kiekvienoje dalyje)
    dal = [f"dalis_{i}" for i in range(1, 6)]
    cva = A["cv"].set_index("variantas").loc["parinktas", dal].astype(float).to_numpy()
    cvb = B["cv"].set_index("variantas").loc["parinktas", dal].astype(float).to_numpy()
    skirt = cvb - cva
    cv_por = pd.DataFrame({"dalis": range(1, 6), pav_a: cva, pav_b: cvb, "skirtumas_RF_minus_kNN": skirt})
    cv_por.to_csv(out / "3_cv_porinis.csv", **CSV)

    # 4. Porinis testavimo palyginimas
    ok_a = pa["prognozuota"].to_numpy() == y
    ok_b = pb["prognozuota"].to_numpy() == y
    b_ = int((ok_a & ~ok_b).sum())     # kNN teisingai, RF klydo
    c_ = int((~ok_a & ok_b).sum())     # kNN klydo, RF teisingai
    p_mcn = mcnemar_tikslus(b_, c_)

    rng = np.random.default_rng(SEKLA)
    prog_a, prog_b = pa["prognozuota"].to_numpy(), pb["prognozuota"].to_numpy()
    d = np.empty(BOOT)
    n = len(y)
    for i in range(BOOT):
        idx = rng.integers(0, n, n)
        d[i] = (f1_score(y[idx], prog_b[idx], average="macro")
                - f1_score(y[idx], prog_a[idx], average="macro"))
    f1a = f1_score(y, prog_a, average="macro")
    f1b = f1_score(y, prog_b, average="macro")
    porinis = pd.DataFrame([
        {"rodiklis": "CV macro-F1 skirtumas (RF − kNN), vidurkis", "reiksme": skirt.mean()},
        {"rodiklis": "CV macro-F1 skirtumas, SD tarp dalių", "reiksme": skirt.std(ddof=1)},
        {"rodiklis": "CV dalių, kuriose RF geresnis", "reiksme": int((skirt > 0).sum())},
        {"rodiklis": "Testo macro-F1 kNN", "reiksme": f1a},
        {"rodiklis": "Testo macro-F1 RF", "reiksme": f1b},
        {"rodiklis": "Testo macro-F1 skirtumas (RF − kNN)", "reiksme": f1b - f1a},
        {"rodiklis": "Bootstrap 95 % PI apatinė riba", "reiksme": np.percentile(d, 2.5)},
        {"rodiklis": "Bootstrap 95 % PI viršutinė riba", "reiksme": np.percentile(d, 97.5)},
        {"rodiklis": "Abu teisingai", "reiksme": int((ok_a & ok_b).sum())},
        {"rodiklis": "Tik kNN teisingai (RF klydo)", "reiksme": b_},
        {"rodiklis": "Tik RF teisingai (kNN klydo)", "reiksme": c_},
        {"rodiklis": "Abu klydo", "reiksme": int((~ok_a & ~ok_b).sum())},
        {"rodiklis": "McNemar tikslusis p (dvipusis)", "reiksme": p_mcn},
    ])
    porinis.to_csv(out / "4_porinis_palyginimas.csv", **CSV)

    # 5. Klaidų sutapimas ir pavyzdžiai
    viso = pd.DataFrame({"id": pa.index, "tikra": y, "kNN": prog_a, "RF": prog_b,
                         "kNN_teisingai": ok_a, "RF_teisingai": ok_b,
                         "p_tikros_kNN": [pa.at[i, f"p_{t}"] for i, t in zip(pa.index, y)],
                         "p_tikros_RF": [pb.at[i, f"p_{t}"] for i, t in zip(pa.index, y)]})
    klaidos = viso[~viso["kNN_teisingai"] | ~viso["RF_teisingai"]].copy()
    klaidos["grupe"] = np.select(
        [~klaidos["kNN_teisingai"] & ~klaidos["RF_teisingai"], ~klaidos["kNN_teisingai"]],
        ["abu klydo", "tik kNN klydo"], "tik RF klydo")
    pozymiai = [c for c in A["klaidos"].columns if c not in (
        "id", "tikra", "prognozuota", "p_prognozuotos", "p_tikros", "kaimynu_tikros_is_10",
        "kaimynu_prognozuotos_is_10", "galima_priezastis", "isskirtiniai_pozymiai")]
    info = pd.concat([A["klaidos"], B["klaidos"]]).drop_duplicates("id").set_index("id")
    klaidos = klaidos.join(info[["kaimynu_tikros_is_10", "kaimynu_prognozuotos_is_10",
                                 "galima_priezastis", "isskirtiniai_pozymiai"] + pozymiai], on="id")
    # pirmiausia abiejų metodų klaidos, kuriose abu „užtikrinti“ (maža tikros klasės tikimybė)
    klaidos["p_tikros_vid"] = (klaidos["p_tikros_kNN"] + klaidos["p_tikros_RF"]) / 2
    tvarka = {"abu klydo": 0, "tik kNN klydo": 1, "tik RF klydo": 2}
    klaidos = klaidos.sort_values(["grupe", "p_tikros_vid"], key=lambda s: s.map(tvarka) if s.name == "grupe" else s)
    klaidos.to_csv(out / "5_klaidu_sutapimas.csv", **CSV)
    pd.crosstab([klaidos["grupe"], klaidos["tikra"]], [klaidos["kNN"], klaidos["RF"]]) \
        .to_csv(out / "5_klaidu_tipai.csv", encoding="utf-8-sig")

    # Klasių medianos mokymo imtyje (pavyzdžių interpretacijai)
    clean = pd.read_csv(Path(args.knn) / "A25_clean.csv")
    mok_id = A["indeksai"].loc[A["indeksai"]["imtis"] == "mokymas", "id"]
    med = clean[clean["id"].isin(mok_id)].groupby("class")[pozymiai].median().T
    med.to_csv(out / "5_klasiu_medianos_mokymas.csv", encoding="utf-8-sig", float_format="%.6g")

    # 6. Grafikai
    # 6a. Klaidų matricos greta
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, pav, prog in ((axs[0], pav_a, prog_a), (axs[1], pav_b, prog_b)):
        cm = confusion_matrix(y, prog, labels=klases)
        ConfusionMatrixDisplay(cm, display_labels=klases).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set(title=f"{pav} (klaidų: {int((prog != y).sum())})", xlabel="Prognozuota", ylabel="Tikra")
    issaugoti(fig, out / "6_klaidu_matricos.png")

    # 6b. Klasių F1, preciziškumas ir jautrumas greta
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    x = np.arange(len(klases))
    for ax, m, pav in zip(axs, ["precision", "recall", "F1"], ["Preciziškumas", "Jautrumas", "F1"]):
        for j, (met, sp) in enumerate(((pav_a, "tab:blue"), (pav_b, "tab:green"))):
            v = kl[kl["metodas"] == met].set_index("klase").loc[klases, m]
            ax.bar(x + (j - .5) * .38, v, .38, label=met, color=sp)
            for xi, vi in zip(x, v):
                ax.text(xi + (j - .5) * .38, vi + .01, f"{vi:.2f}", ha="center", fontsize=8)
        ax.set_xticks(x, klases)
        ax.set_ylim(0, 1.08)
        ax.set_title(pav)
        ax.grid(axis="y", alpha=.3)
    axs[0].legend(loc="lower left")
    issaugoti(fig, out / "6_klasiu_rodikliai.png")

    # 6c. ROC ir PR kreivės: abu metodai kiekvienai klasei
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    for j, k in enumerate(klases):
        yb = (y == k).astype(int)
        for met, prog_df, sp in ((pav_a, pa, "tab:blue"), (pav_b, pb, "tab:green")):
            s = prog_df[f"p_{k}"].to_numpy()
            fpr, tpr, _ = roc_curve(yb, s)
            pr, rc, _ = precision_recall_curve(yb, s)
            axs[0, j].plot(fpr, tpr, color=sp, label=f"{met} (AUC={auc(fpr, tpr):.3f})")
            axs[1, j].plot(rc, pr, color=sp, label=f"{met} (AUC={auc(rc, pr):.3f})")
        axs[0, j].plot([0, 1], [0, 1], "k--", lw=.8)
        axs[1, j].axhline(yb.mean(), ls=":", color="grey", lw=.8)
        axs[0, j].set(title=f"{k}: ROC", xlabel="FPR (1 − specifiškumas)", ylabel="TPR (jautrumas)")
        axs[1, j].set(title=f"{k}: PR", xlabel="Jautrumas", ylabel="Preciziškumas", ylim=(0, 1.03))
        axs[0, j].legend(loc="lower right", fontsize=8)
        axs[1, j].legend(loc="lower left", fontsize=8)
    issaugoti(fig, out / "6_roc_pr_palyginimas.png")

    # 6d. CV dalimis
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, 6), cva, "o-", label=f"{pav_a} ({cva.mean():.3f} ± {cva.std():.3f})")
    ax.plot(range(1, 6), cvb, "s-", color="tab:green", label=f"{pav_b} ({cvb.mean():.3f} ± {cvb.std():.3f})")
    ax.set(xticks=range(1, 6), xlabel="CV dalis", ylabel="Validavimo macro-F1",
           title="Parinktų modelių macro-F1 tose pačiose CV dalyse")
    ax.legend()
    ax.grid(alpha=.3)
    issaugoti(fig, out / "6_cv_dalimis.png")

    # Išvestis į ekraną
    pd.set_option("display.width", 200)
    print(suv[["metodas", "variantas", "CV_macroF1_vid", "CV_SD", "test_macro_F1",
               "test_balanced_accuracy", "test_accuracy", "test_ROC_AUC_macro",
               "test_PR_AUC_macro"]].round(4).to_string(index=False))
    print()
    print(kl.round(4).to_string(index=False))
    print()
    print(cv_por.round(4).to_string(index=False))
    print()
    print(porinis.round(4).to_string(index=False))
    print(f"\nRezultatai: {out.resolve()}")


if __name__ == "__main__":
    main()
