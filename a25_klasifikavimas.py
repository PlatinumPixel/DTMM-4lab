# -*- coding: utf-8 -*-
"""
DTMM 4 laboratorinis darbas: A25 (plieno plokščių defektai) klasifikavimas
originalioje 25 požymių erdvėje.

Paleidimas:
    python A25_4_klasifikavimas.py A25.csv
    python A25_4_klasifikavimas.py A25.csv --isvestis rez4

Įgyvendinti kNN ir atsitiktinis miškas (RF). Kiti grupės nariai savo metodą
prideda funkcijoje metodai().
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc,
                             balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                   RobustScaler, StandardScaler)

# ------------------------------------------------------------------ nustatymai
SEKLA = 42
TESTO_DALIS = 0.20
CV_DALYS = 5
METRIKA = "f1_macro"          # pagrindinė metrika, pasirinkta IŠ ANKSTO
KLASE = "class"
# Dydžio požymiai, kuriems (kaip ankstesniuose darbuose) tiriama log transformacija
DYDZIO = ["Pixels_Areas", "X_Perimeter", "Y_Perimeter", "Sum_of_Luminosity"]


# ------------------------------------------------------------- duomenų valymas
def paruosti_duomenis(kelias):
    """Deterministinės (kiekvienai eilutei atskirai taikomos) taisyklės.

    Jokia taisyklė nenaudoja klasės žymos ar visos aibės statistikų,
    todėl jas saugu taikyti prieš dalijimą į mokymo ir testavimo imtis.
    """
    d = pd.read_csv(kelias)
    d.insert(0, "id", np.arange(1, len(d) + 1))   # id = duomenų eilutės nr. faile
    zurnalas = []

    def irasyti(maska, stulpelis, naujos, taisykle):
        for i in d.index[maska]:
            zurnalas.append({"id": d.at[i, "id"], "stulpelis": stulpelis,
                             "sena_reiksme": d.at[i, stulpelis],
                             "nauja_reiksme": naujos.at[i], "taisykle": taisykle})
        d.loc[maska, stulpelis] = naujos[maska]

    pradinis = len(d)
    dubl = d.duplicated(subset=[c for c in d.columns if c != "id"])
    dubl_id = d.loc[dubl, "id"].tolist()
    d = d.loc[~dubl].copy()

    # 1. Duomenų tipai
    d["Steel_Plate_Thickness"] = pd.to_numeric(
        d["Steel_Plate_Thickness"].astype(str).str.replace("mm", "", regex=False).str.strip())
    lum_tekstas = d["Luminosity_Index"].copy()
    d["Luminosity_Index"] = pd.to_numeric(lum_tekstas, errors="coerce")
    for i in d.index[d["Luminosity_Index"].isna()]:
        zurnalas.append({"id": d.at[i, "id"], "stulpelis": "Luminosity_Index",
                         "sena_reiksme": lum_tekstas.at[i], "nauja_reiksme": np.nan,
                         "taisykle": "neskaitinis įrašas -> praleista reikšmė"})

    def neatitinka(stulpelis, skaiciuota, tol=0.002):
        return d[stulpelis].isna() | ((d[stulpelis] - skaiciuota).abs() > tol)

    # 2. Y_Maximum < Y_Minimum: atkuriama iš Log_Y_Index = log10(Y_max - Y_min)
    m = d["Y_Maximum"] < d["Y_Minimum"]
    irasyti(m, "Y_Maximum", d["Y_Minimum"] + (10 ** d["Log_Y_Index"]).round().astype(int),
            "Y_max = Y_min + 10^Log_Y_Index")

    dx = d["X_Maximum"] - d["X_Minimum"]
    dy = d["Y_Maximum"] - d["Y_Minimum"]

    # 3. Neteisingi perimetrai (neigiami arba neatitinka Edges indekso)
    for perim, indeksas, ilgis in (("X_Perimeter", "Edges_X_Index", dx),
                                   ("Y_Perimeter", "Edges_Y_Index", dy)):
        m = (d[perim] <= 0) | ((d[indeksas] - ilgis / d[perim]).abs() > 0.002)
        irasyti(m, perim, (ilgis / d[indeksas]).round().astype(int), f"{perim} = ilgis / {indeksas}")

    # 4. Praleistos arba formulėms prieštaraujančios išvestinės reikšmės
    formules = {
        "LogOfAreas": (np.log10(d["Pixels_Areas"]), "log10(Pixels_Areas)"),
        "Square_Index": (np.minimum(dx, dy) / np.maximum(dx, dy), "min(dx,dy)/max(dx,dy)"),
        "Orientation_Index": (pd.Series(np.where(dx > dy, dy / dx - 1, 1 - dx / dy), index=d.index),
                              "dy/dx-1, jei dx>dy, kitaip 1-dx/dy"),
        "Luminosity_Index": (d["Sum_of_Luminosity"] / d["Pixels_Areas"] / 128 - 1,
                             "Sum_of_Luminosity/Pixels_Areas/128-1"),
    }
    for stulpelis, (skaiciuota, aprasas) in formules.items():
        irasyti(neatitinka(stulpelis, skaiciuota), stulpelis, skaiciuota.round(4), aprasas)

    # 5. Fiziškai neįmanomas šviesumas: vidurkis mažesnis už minimumą.
    #    Tikros reikšmės atkurti negalima -> praleista; ją užpildys imputeris,
    #    išmokytas TIK mokymo dalyje.
    vid = d["Sum_of_Luminosity"] / d["Pixels_Areas"]
    blogas = vid < d["Minimum_of_Luminosity"] - 1
    bloga_min = blogas & (d["Minimum_of_Luminosity"] == d["Maximum_of_Luminosity"])
    tuscia = pd.Series(np.nan, index=d.index)
    # sveikųjų skaičių stulpeliai paverčiami float, kad tilptų praleista reikšmė
    d = d.astype({"Minimum_of_Luminosity": float, "Sum_of_Luminosity": float})
    irasyti(bloga_min, "Minimum_of_Luminosity", tuscia, "min = max > vidurkį -> praleista")
    for stulpelis in ("Sum_of_Luminosity", "Luminosity_Index"):
        irasyti(blogas & ~bloga_min, stulpelis, tuscia, "vidurkis < minimumą -> praleista")

    info = {"pradinis": pradinis, "dublikatai": len(dubl_id), "dublikatu_id": dubl_id,
            "po_valymo": len(d), "praleista_po_valymo": int(d.isna().sum().sum())}
    return d.reset_index(drop=True), pd.DataFrame(zurnalas), info


# ------------------------------------------------------------------- grandinės
def log_dydzio(X):
    """log10 keturiems dydžio požymiams (stulpelių vardai išlieka)."""
    X = X.copy()
    X[DYDZIO] = np.log10(X[DYDZIO].clip(lower=1))
    return X


def logaritmas():
    return FunctionTransformer(log_dydzio, feature_names_out="one-to-one")


def metodai():
    """Klasifikatorių sąrašas. Kiekvienas įrašas:
        "raktas": (pavadinimas, grandinė, parametrų tinklelis, parametras grafikui)

    Praleistų reikšmių užpildymas ir normavimas yra grandinės (Pipeline) dalys,
    todėl kiekvienoje CV iteracijoje išmokstami tik iš tos iteracijos mokymo dalies.
    Klasifikatoriaus žingsnis grandinėje visada vadinamas "clf".
    """
    def imp():
        return ("imputer", SimpleImputer(strategy="median").set_output(transform="pandas"))

    return {
        # ---------------------------------------------------------------- kNN
        "knn": (
            "kNN",
            Pipeline([imp(), ("log", "passthrough"), ("scaler", RobustScaler()),
                      ("clf", KNeighborsClassifier())]),
            {"log": ["passthrough", logaritmas()],
             "scaler": [RobustScaler(), StandardScaler(), MinMaxScaler()],
             "clf__n_neighbors": [1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31],
             "clf__weights": ["uniform", "distance"],
             "clf__p": [1, 2]},
            "clf__n_neighbors",
        ),

        # ------------------------------------------------- atsitiktinis miškas
        # Medžiai skaido pagal slenksčius, todėl normavimas ir log transformacija
        # sprendimų nekeičia; grandinėje lieka tik praleistų reikšmių užpildymas.
        # Pradinis modelis – scikit-learn numatytosios reikšmės
        # (n_estimators=100, max_features="sqrt", max_depth=None,
        #  min_samples_leaf=1, criterion="gini").
        # Medžių skaičius tinklelyje nederinamas: daugiau medžių tik stabilizuoja
        # balsavimą, todėl paieškoje fiksuojama 500, o pakankamumas tikrinamas
        # OOB klaidos kreive (3_rf_oob.png).
        "rf": (
            "Atsitiktinis miškas",
            Pipeline([imp(), ("clf", RandomForestClassifier(random_state=SEKLA, n_jobs=1))]),
            # max_features: sqrt(25)=5, 0.3->7, 0.5->12, 0.7->17, 1.0->25 požymiai
            # (1.0 – paprastas bagging be atsitiktinės požymių atrankos).
            {"clf__n_estimators": [500],
             "clf__max_features": ["sqrt", 0.3, 0.5, 0.7, 1.0],
             "clf__max_depth": [None, 10],
             "clf__min_samples_leaf": [1, 3],
             "clf__criterion": ["gini", "entropy"]},
            "clf__max_features",
        ),

        # ------------------------------------------------ VIETA KITAM NARIUI 2
        # 1) Failo viršuje importuokite savo klasifikatorių.
        # 2) Atkomentuokite įrašą ir užpildykite.
        #
        # "raktas1": (                      # trumpas vardas be tarpų (failų vardams)
        #     "Metodo pavadinimas",
        #     Pipeline([imp(), ("clf", JusuKlasifikatorius(random_state=SEKLA))]),
        #     {"clf__parametras1": [...],
        #      "clf__parametras2": [...]},
        #     "clf__parametras1",           # pagal jį braižomas CV grafikas
        # ),
        # Pastaba: random_state nurodykite tik jei klasifikatorius jį turi.
        # Jei metodui reikia normavimo, pridėkite ("scaler", RobustScaler()) prieš "clf".
    }


def geriausias_indeksas(cv_results):
    """Didžiausias CV vidurkis; esant lygiam vidurkiui – mažiausias SD."""
    vid = np.round(cv_results["mean_test_score"], 6)
    sd = np.nan_to_num(cv_results["std_test_score"], nan=np.inf)
    return int(np.lexsort((sd, -vid))[0])


def aprasyti(v):
    """Parametro reikšmė suprantamu tekstu."""
    if isinstance(v, str) and v == "passthrough":
        return "nėra"
    if isinstance(v, FunctionTransformer):
        return "log10 (dydžio požymiai)"
    if isinstance(v, (RobustScaler, StandardScaler, MinMaxScaler)):
        return type(v).__name__
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# --------------------------------------------------------------------- grafikai
def issaugoti(fig, kelias):
    fig.tight_layout()
    fig.savefig(kelias, dpi=150)
    plt.close(fig)


def braizyti_cv(res, raktas, pavadinimas, kelias):
    """Geriausias CV rezultatas kiekvienai pasirinkto hiperparametro reikšmei."""
    stulp = "param_" + raktas
    t = res.assign(_p=res[stulp].map(aprasyti))
    g = t.loc[t.groupby("_p", sort=False)["mean_test_score"].idxmax()]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(g))
    ax.errorbar(x, g["mean_test_score"], yerr=g["std_test_score"], marker="o", capsize=3)
    ax.set_xticks(x, g["_p"])
    ax.set_xlabel(raktas.replace("clf__", ""))
    ax.set_ylabel("CV macro-F1 (vid. ± SD)")
    ax.set_title(f"{pavadinimas}: hiperparametro įtaka")
    ax.grid(alpha=.3)
    issaugoti(fig, kelias)


def kreives(y_test, proba, klases, pavadinimas, kelias):
    """ROC ir PR kreivės „viena prieš likusias“; PR-AUC – trapecijų metodu."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8))
    eil = []
    for j, k in enumerate(klases):
        yb = (np.asarray(y_test) == k).astype(int)
        fpr, tpr, _ = roc_curve(yb, proba[:, j])
        prec, rec, _ = precision_recall_curve(yb, proba[:, j])
        roc, pr = roc_auc_score(yb, proba[:, j]), auc(rec, prec)
        a1.plot(fpr, tpr, label=f"{k} (AUC={roc:.3f})")
        linija, = a2.plot(rec, prec, label=f"{k} (AUC={pr:.3f})")
        a2.axhline(yb.mean(), ls=":", lw=.8, color=linija.get_color())
        eil.append({"klase": k, "ROC_AUC": roc, "PR_AUC": pr, "klases_dalis": yb.mean()})
    a1.plot([0, 1], [0, 1], "k--", lw=.8)
    a1.set(xlabel="FPR (1 − specifiškumas)", ylabel="TPR (jautrumas)", title=f"{pavadinimas}: ROC")
    a2.set(xlabel="Jautrumas (recall)", ylabel="Preciziškumas", title=f"{pavadinimas}: PR", ylim=(0, 1.03))
    a1.legend(loc="lower right")
    a2.legend(loc="lower left")
    issaugoti(fig, kelias)
    return eil


def rf_papildomi(modelis, res, tinklelis, grafiko_parametras, X_tr, y_tr, X_te, y_te, out, csv):
    """Atsitiktinio miško papildomi rezultatai.

    1) Kitų hiperparametrų įtaka CV macro-F1 (po vieną grafiką kiekvienam).
    2) OOB klaida priklausomai nuo medžių skaičiaus parinktais parametrais
       (tik mokymo imtis).
    3) Požymių svarba: MDI (iš išmokyto miško, mokymo imtis) ir permutacinė
       svarba testavimo imtyje (macro-F1 sumažėjimas). Svarba skaičiuojama jau
       parinktam modeliui ir parametrų pasirinkimui nenaudojama.
    """
    for param in tinklelis:
        if param != grafiko_parametras and len(tinklelis[param]) > 1:
            braizyti_cv(res, param, "Atsitiktinis miškas",
                        out / f"3_rf_hiperparametras_{param.replace('clf__', '')}.png")

    # OOB klaida pagal medžių skaičių
    clf = modelis.named_steps["clf"]
    Z_tr = modelis.named_steps["imputer"].transform(X_tr)
    oob_mod = clone(clf).set_params(oob_score=True, warm_start=True, n_jobs=-1)
    medziai = [25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000]
    oob = []
    for n in medziai:
        oob_mod.set_params(n_estimators=n).fit(Z_tr, y_tr)
        oob.append({"medziu": n, "OOB_tikslumas": oob_mod.oob_score_,
                    "OOB_klaida": 1 - oob_mod.oob_score_})
    oob = pd.DataFrame(oob)
    oob.to_csv(out / "3_rf_oob.csv", **csv)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(oob["medziu"], oob["OOB_klaida"], marker="o")
    ax.axvline(clf.n_estimators, ls="--", color="grey", lw=.8, label=f"parinkta: {clf.n_estimators}")
    ax.set(xlabel="Medžių skaičius", ylabel="OOB klaida (1 − tikslumas)",
           title="Atsitiktinis miškas: OOB klaida mokymo imtyje")
    ax.legend()
    ax.grid(alpha=.3)
    issaugoti(fig, out / "3_rf_oob.png")

    # Požymių svarba
    perm = permutation_importance(modelis, X_te, y_te, scoring=METRIKA, n_repeats=10,
                                  random_state=SEKLA, n_jobs=-1)
    sv = pd.DataFrame({"pozymis": X_tr.columns, "MDI": clf.feature_importances_,
                       "perm_vid": perm.importances_mean, "perm_SD": perm.importances_std})
    sv = sv.sort_values("MDI", ascending=False)
    sv.to_csv(out / "3_rf_pozymiu_svarba.csv", **csv)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.5), sharey=True)
    y = np.arange(len(sv))[::-1]
    a1.barh(y, sv["MDI"])
    a1.set(yticks=y, yticklabels=sv["pozymis"], xlabel="MDI (vidutinis priemaišos sumažėjimas)",
           title="MDI svarba (mokymo imtis)")
    a2.barh(y, sv["perm_vid"], xerr=sv["perm_SD"], color="tab:orange", capsize=2)
    a2.axvline(0, color="k", lw=.6)
    a2.set(xlabel="macro-F1 sumažėjimas", title="Permutacinė svarba (testavimo imtis, 10 kart.)")
    for a in (a1, a2):
        a.grid(axis="x", alpha=.3)
    issaugoti(fig, out / "3_rf_pozymiu_svarba.png")


# ---------------------------------------------------------------- klaidų analizė
def klaidu_analize(modelis, X_tr, y_tr, X_te, y_te, pred, proba, id_te):
    """Klaidingai klasifikuoti testo objektai ir duomenimis pagrįstos priežastys.

    Aprašomoji analizė: kaimynai ir medianos skaičiuojami tik iš mokymo imties,
    atstumai – log + RobustScaler erdvėje (vienoda visiems metodams).
    """
    pre = Pipeline([("imp", SimpleImputer(strategy="median").set_output(transform="pandas")),
                    ("log", logaritmas()), ("sc", RobustScaler())]).fit(X_tr)
    Z_tr, Z_te = pre.transform(X_tr), pre.transform(X_te)
    nn = NearestNeighbors(n_neighbors=10).fit(Z_tr)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    med = {k: np.median(Z_tr[y_tr == k], axis=0) for k in modelis.classes_}
    klases = list(modelis.classes_)

    eil = []
    for i in np.flatnonzero(pred != y_te):
        tikra, prog = y_te[i], pred[i]
        kaim = y_tr[nn.kneighbors(Z_te[i:i + 1])[1][0]]
        n_tikra, n_prog = int((kaim == tikra).sum()), int((kaim == prog).sum())
        # požymiai, labiausiai „traukiantys“ objektą prie prognozuotos klasės
        nauda = np.abs(Z_te[i] - med[tikra]) - np.abs(Z_te[i] - med[prog])
        top = [f"{X_te.columns[j]}={X_te.iloc[i, j]:g} (mediana {tikra}: "
               f"{X_tr.iloc[y_tr == tikra, j].median():g}; {prog}: "
               f"{X_tr.iloc[y_tr == prog, j].median():g})"
               for j in np.argsort(-nauda)[:3] if nauda[j] > 0]
        p_prog, p_tikra = proba[i, klases.index(prog)], proba[i, klases.index(tikra)]
        if n_prog >= 7:
            priezastis = "objektas yra kitos klasės apsuptyje (netipinis savo klasei)"
        elif n_tikra >= 7:
            priezastis = "kaimynai daugiausia tikros klasės – klaidą lemia modelio sprendimo riba"
        else:
            priezastis = "klasių persidengimo sritis (mišrūs kaimynai)"
        eil.append({"id": id_te[i], "tikra": tikra, "prognozuota": prog,
                    "p_prognozuotos": round(float(p_prog), 3), "p_tikros": round(float(p_tikra), 3),
                    "kaimynu_tikros_is_10": n_tikra, "kaimynu_prognozuotos_is_10": n_prog,
                    "galima_priezastis": priezastis, "isskirtiniai_pozymiai": " | ".join(top),
                    **X_te.iloc[i].to_dict()})
    t = pd.DataFrame(eil)
    # pirmiausia „užtikrintos“ klaidos
    return t.sort_values("p_prognozuotos", ascending=False) if len(t) else t


# ----------------------------------------------------------------------- pagrindas
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("duomenys", help="originalus A25.csv")
    ap.add_argument("--isvestis", default="rezultatai_knn")
    ap.add_argument("--metodai", nargs="+", default=list(metodai()), choices=list(metodai()))
    ap.add_argument("--branduoliai", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.isvestis)
    out.mkdir(parents=True, exist_ok=True)
    csv = dict(index=False, encoding="utf-8-sig", float_format="%.6g")

    # 1. Duomenys
    d, zurnalas, info = paruosti_duomenis(args.duomenys)
    pozymiai = [c for c in d.columns if c not in ("id", KLASE)]
    assert len(pozymiai) == 25
    X, y, ids = d[pozymiai].astype(float), d[KLASE], d["id"].to_numpy()
    d.to_csv(out / "A25_clean.csv", index=False)
    print(f"Objektų: {info['pradinis']} -> {info['po_valymo']} (dublikatų {info['dublikatai']}), "
          f"pataisymų: {len(zurnalas)}, praleistų reikšmių liko: {info['praleista_po_valymo']}")
    print(y.value_counts().to_string())

    # 2. Vienas bendras padalijimas visiems metodams
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, ids, test_size=TESTO_DALIS, stratify=y, random_state=SEKLA)
    skf = StratifiedKFold(n_splits=CV_DALYS, shuffle=True, random_state=SEKLA)
    dalys = list(skf.split(X_tr, y_tr))
    cv_nr = np.zeros(len(X_tr), int)
    for nr, (_, val) in enumerate(dalys, 1):
        cv_nr[val] = nr
    assert not set(id_tr) & set(id_te)
    indeksai = pd.concat([
        pd.DataFrame({"id": id_tr, "imtis": "mokymas", "cv_dalis": cv_nr, KLASE: y_tr.values}),
        pd.DataFrame({"id": id_te, "imtis": "testas", "cv_dalis": 0, KLASE: y_te.values}),
    ]).sort_values("id")
    indeksai.to_csv(out / "2_indeksai.csv", **csv)
    pasisk = indeksai.groupby(["imtis", "cv_dalis", KLASE]).size().unstack()
    pasisk.to_csv(out / "2_klasiu_pasiskirstymas.csv", encoding="utf-8-sig")
    print(f"\nMokymas: {len(X_tr)}, testas: {len(X_te)}\n{pasisk.to_string()}")

    # 3. Klasifikatoriai
    suvestine, klasiu, auc_eil, cv_dalimis, klaidingi_id = [], [], [], [], {}
    for raktas in args.metodai:
        pav, grandine, tinklelis, grafiko_parametras = metodai()[raktas]
        print(f"\n===== {pav} =====")

        pradiniai_cv = cross_val_score(clone(grandine), X_tr, y_tr, cv=dalys, scoring=METRIKA)
        pradinis = clone(grandine).fit(X_tr, y_tr)

        t0 = time.time()
        paieska = GridSearchCV(clone(grandine), tinklelis, scoring=METRIKA, cv=dalys,
                               refit=geriausias_indeksas, n_jobs=args.branduoliai,
                               error_score="raise", return_train_score=True)
        paieska.fit(X_tr, y_tr)           # testo imtis čia nedalyvauja
        trukme = time.time() - t0

        res = pd.DataFrame(paieska.cv_results_)
        i = paieska.best_index_
        parinkti_cv = np.array([res.at[i, f"split{s}_test_score"] for s in range(CV_DALYS)])
        parametrai = "; ".join(f"{k.replace('clf__', '')}={aprasyti(v)}"
                               for k, v in paieska.best_params_.items())
        print(f"Kombinacijų: {len(res)}, paieška {trukme:.1f} s\nParinkta: {parametrai}")

        lentele = res[[c for c in res.columns if c.startswith("param_")
                       or c.endswith("test_score") or c == "mean_train_score"]].copy()
        for c in lentele.filter(like="param_").columns:
            lentele[c] = res[c].map(aprasyti)
        lentele.sort_values(["rank_test_score", "std_test_score"]).to_csv(
            out / f"3_{raktas}_cv_visi_deriniai.csv", **csv)

        for variantas, sk in (("pradinis", pradiniai_cv), ("parinktas", parinkti_cv)):
            cv_dalimis.append({"metodas": pav, "variantas": variantas,
                               **{f"dalis_{n + 1}": v for n, v in enumerate(sk)},
                               "vidurkis": sk.mean(), "SD": sk.std()})

        # Galutinis įvertinimas testavimo imtyje
        for variantas, modelis, sk in (("pradinis", pradinis, pradiniai_cv),
                                       ("parinktas", paieska.best_estimator_, parinkti_cv)):
            t0 = time.perf_counter()
            clone(modelis).fit(X_tr, y_tr)
            mok = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = modelis.predict(X_te)
            prog_t = time.perf_counter() - t0
            proba = modelis.predict_proba(X_te)
            klases = list(modelis.classes_)
            aucs = [(roc_auc_score(y_te == k, proba[:, j]),
                     auc(*precision_recall_curve(y_te == k, proba[:, j])[1::-1]))
                    for j, k in enumerate(klases)]
            suvestine.append({
                "metodas": pav, "variantas": variantas,
                "parametrai": parametrai if variantas == "parinktas" else "numatytieji",
                "CV_macroF1_vid": sk.mean(), "CV_SD": sk.std(),
                "test_accuracy": accuracy_score(y_te, pred),
                "test_macro_F1": f1_score(y_te, pred, average="macro"),
                "test_balanced_accuracy": balanced_accuracy_score(y_te, pred),
                "test_ROC_AUC_macro": np.mean([a[0] for a in aucs]),
                "test_PR_AUC_macro": np.mean([a[1] for a in aucs]),
                "mokymo_laikas_s": mok, "prognozes_laikas_s": prog_t})
            rep = classification_report(y_te, pred, output_dict=True, zero_division=0)
            for k in klases:
                klasiu.append({"metodas": pav, "variantas": variantas, "klase": k,
                               "precision": rep[k]["precision"], "recall": rep[k]["recall"],
                               "F1": rep[k]["f1-score"], "objektu": int(rep[k]["support"])})

        # Toliau – tik parinktas modelis
        modelis = paieska.best_estimator_
        pred, proba, klases = modelis.predict(X_te), modelis.predict_proba(X_te), modelis.classes_
        print(classification_report(y_te, pred, digits=3))

        cm = confusion_matrix(y_te, pred, labels=klases)
        pd.DataFrame(cm, index=[f"tikra_{k}" for k in klases], columns=[f"prog_{k}" for k in klases]) \
            .to_csv(out / f"4_{raktas}_klaidu_matrica.csv", encoding="utf-8-sig")
        fig, ax = plt.subplots(figsize=(5.8, 5))
        ConfusionMatrixDisplay(cm, display_labels=klases).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set(title=f"{pav}: klaidų matrica (testas)", xlabel="Prognozuota", ylabel="Tikra")
        issaugoti(fig, out / f"4_{raktas}_klaidu_matrica.png")

        for e in kreives(y_te, proba, klases, pav, out / f"4_{raktas}_roc_pr.png"):
            auc_eil.append({"metodas": pav, **e})

        klaidos = klaidu_analize(modelis, X_tr, y_tr, X_te, y_te, pred, proba, id_te)
        klaidos.to_csv(out / f"5_{raktas}_klaidos.csv", **csv)
        klaidingi_id[raktas] = set(klaidos["id"]) if len(klaidos) else set()
        pd.DataFrame({"id": id_te, "tikra": y_te.values, "prognozuota": pred,
                      **{f"p_{k}": proba[:, j] for j, k in enumerate(klases)}}) \
            .to_csv(out / f"5_{raktas}_testo_prognozes.csv", **csv)

        braizyti_cv(res, grafiko_parametras, pav, out / f"3_{raktas}_hiperparametras.png")

        # Metodui specifiniai papildomi rezultatai
        if raktas == "rf":
            rf_papildomi(modelis, res, tinklelis, grafiko_parametras,
                         X_tr, y_tr, X_te, y_te, out, csv)
        # VIETA: kitų metodų papildomi grafikai dedami čia su sąlyga
        # if raktas == "raktas2":  (klasifikatorius – modelis.named_steps["clf"]).

    # 4. Grupės palyginimas
    suv = pd.DataFrame(suvestine)
    suv.to_csv(out / "6_suvestine.csv", **csv)
    pd.DataFrame(klasiu).to_csv(out / "6_klasiu_rodikliai.csv", **csv)
    pd.DataFrame(auc_eil).to_csv(out / "6_auc.csv", **csv)
    pd.DataFrame(cv_dalimis).to_csv(out / "6_cv_dalimis.csv", **csv)

    visos = set().union(*klaidingi_id.values())
    bendros = pd.DataFrame([{"id": i, "tikra": y.iloc[np.flatnonzero(ids == i)[0]],
                             **{metodai()[r][0]: int(i in s) for r, s in klaidingi_id.items()},
                             "klydo_metodu": sum(i in s for s in klaidingi_id.values())}
                            for i in sorted(visos)])
    if len(klaidingi_id) > 1 and len(bendros):
        bendros.sort_values(["klydo_metodu", "id"], ascending=[False, True]) \
            .to_csv(out / "6_bendros_klaidos.csv", **csv)

    par = suv[suv["variantas"] == "parinktas"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(par))
    ax.bar(x - .2, par["CV_macroF1_vid"], .4, yerr=par["CV_SD"], capsize=4, label="CV macro-F1 (±SD)")
    ax.bar(x + .2, par["test_macro_F1"], .4, label="Testo macro-F1")
    ax.set_xticks(x, par["metodas"])
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.set_title("Klasifikatorių palyginimas")
    issaugoti(fig, out / "6_palyginimas.png")

    # 5. Aplinka (priedui)
    (out / "7_aplinka.txt").write_text("\n".join([
        f"Python {sys.version.split()[0]} ({platform.system()})",
        f"numpy {np.__version__}", f"pandas {pd.__version__}",
        f"scikit-learn {sklearn.__version__}", f"matplotlib {matplotlib.__version__}",
        f"sėkla {SEKLA}, testo dalis {TESTO_DALIS}, CV dalys {CV_DALYS}, metrika {METRIKA}",
        f"dublikatų id: {info['dublikatu_id']}"]), encoding="utf-8")

    print("\n===== SUVESTINĖ =====")
    print(suv[["metodas", "variantas", "CV_macroF1_vid", "CV_SD", "test_macro_F1",
               "test_balanced_accuracy"]].round(4).to_string(index=False))
    print(f"\nRezultatai: {out.resolve()}")


if __name__ == "__main__":
    main()