# DTMM 4 laboratorinis darbas

Šis projektas klasifikuoja plieno plokščių defektus iš `A25.csv` duomenų failo, naudodamas 25 pradinius požymius.
Programa valdo duomenis, padalija juos į mokymo ir testo imtis, atrenka geriausius klasifikatorių hiperparametrus kryžmine patikra ir sukuria klasifikavimo rezultatus bei grafikus.

Įgyvendinti kNN (`k` artimiausių kaimynų) ir atsitiktinio miško (RF) klasifikatoriai. Abu yra tame pačiame skripte ir naudoja tą patį duomenų paruošimą, tuos pačius mokymo / testo indeksus ir tas pačias CV dalis.

## Reikalavimai

- Python 3.10 arba naujesnė versija
- NumPy
- pandas
- scikit-learn
- Matplotlib

Projektas buvo paleistas su:

- Python 3.14.0
- NumPy 2.5.5
- pandas 3.1.2
- scikit-learn 1.10.0
- Matplotlib 3.11.2

## Projekto failai

- `a25_klasifikavimas.py` – pagrindinė klasifikavimo programa (kNN ir RF)
- `a25_palyginimas.py` – kNN ir RF rezultatų palyginimas ir klaidų analizė (skaito jau sugeneruotus rezultatus)
- `A25.csv` – originalūs duomenys
- `A25_clean.csv` – išvalyti duomenys
- `A25_normuotas.csv` – papildomas normuotų duomenų failas
- `rezultatai_kNN/` – kNN rezultatai, lentelės ir grafikai
- `rezultatai_RF/` – atsitiktinio miško rezultatai, lentelės ir grafikai
- `rezultatai_palyginimas/` – kNN ir RF palyginimo lentelės ir grafikai
- `LICENSE` – MIT licencija

## Pasiruošimas Windows sistemoje

Projekto kataloge atverkite terminalą ir sukurkite virtualią aplinką:

```powershell
py -m venv .venv
```

Aktyvuokite virtualią aplinką:

```powershell
.venv\Scripts\Activate.ps1
```

Jei PowerShell blokuoja aktyvavimo scenarijų, vykdymo politiką galite pakeisti tik dabartiniam procesui:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Įdiekite priklausomybes:

```powershell
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn matplotlib
```

## Pasiruošimas macOS / Linux (bash)

Projekto kataloge atverkite terminalą ir sukurkite virtualią aplinką:

```bash
python3 -m venv .venv
```

Aktyvuokite virtualią aplinką:

```bash
source .venv/bin/activate
```

Įdiekite priklausomybes:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn matplotlib
```

Aplinkai išjungti: `deactivate`.

## Paleidimas

Pagrindinė komanda:

```powershell
python a25_klasifikavimas.py A25.csv --isvestis rezultatai_kNN
```

Jei parinktis `--isvestis` nepateikiama, rezultatai bus įrašomi į numatytą `rezultatai_knn` katalogą:

```powershell
python a25_klasifikavimas.py A25.csv
```

Jei `--metodai` nepateikiamas, vykdomi visi įgyvendinti metodai (`knn` ir `rf`). Kiekvieno metodo rezultatai įrašyti atskiruose aplankuose:

```powershell
python a25_klasifikavimas.py A25.csv --metodai knn --isvestis rezultatai_kNN
python a25_klasifikavimas.py A25.csv --metodai rf --isvestis rezultatai_RF
```

Atsitiktinio miško paieška (40 derinių × 5 dalys, po 500 medžių) su 4 branduoliais trunka apie 2 min.

### Metodų palyginimas

Paleidus abu metodus, palyginimo lentelės, poriniai testai ir grafikai sudaromi taip (modeliai iš naujo nemokomi):

```powershell
python a25_palyginimas.py --knn rezultatai_kNN --rf rezultatai_RF --isvestis rezultatai_palyginimas
```

### Paleidimas bash terminale

Komandos tokios pačios kaip aukščiau (`python` – aktyvuotoje virtualioje aplinkoje). Visas darbas nuo pradžių iki palyginimo:

```bash
cd DTMM-4lab
source .venv/bin/activate

python a25_klasifikavimas.py A25.csv --metodai knn --isvestis rezultatai_kNN
python a25_klasifikavimas.py A25.csv --metodai rf --isvestis rezultatai_RF
python a25_palyginimas.py --knn rezultatai_kNN --rf rezultatai_RF --isvestis rezultatai_palyginimas
```

Paleidimas vienu žingsniu, sustojant įvykus klaidai:

```bash
set -e
python a25_klasifikavimas.py A25.csv --metodai knn --isvestis rezultatai_kNN
python a25_klasifikavimas.py A25.csv --metodai rf --isvestis rezultatai_RF
python a25_palyginimas.py
```

Naudojant bash Windows sistemoje (Git Bash), aktyvavimo komanda yra `source .venv/Scripts/activate`.

### Komandos argumentai

- `duomenys` – privalomas CSV failo kelias, pvz. `A25.csv`.
- `--isvestis` – katalogas sugeneruotiems rezultatams įrašyti. Numatytoji reikšmė: `rezultatai_knn`.
- `--metodai` – pasirenkami klasifikatoriai. Palaikomos reikšmės: `knn`, `rf`.
- `--branduoliai` – GridSearchCV procesorių skaičius. `-1` panaudoja visus galimus branduolius.

Pavyzdys su atsitiktinio vykdymo branduolių pasirinkimu:

```powershell
python a25_klasifikavimas.py A25.csv --isvestis rezultatai_kNN --metodai knn --branduoliai -1
```

## Programos eiga

1. Nuskaitomi duomenys ir pridedamas eilutės ID.
2. Pašalinami pilnai pasikartojantys duomenų įrašai.
3. Taisyomos žinomos reikšmių ar formulių neatitiktys.
4. Praleistos reikšmės užpildomos medianomis mokymo imties grandinėje.
5. Po 80 % / 20 % padalijimo mokymo imtyje atliekama 5 dalių stratified cross-validation.
6. Kiekvienam metodui vykdoma hiperparametrų paieška pagal `macro-F1`.
7. Geriausias modelis įvertinamas testo imtyje.
8. Į išvesties katalogą surašomos lentelės, grafikai ir klaidų analizė.

Padalijimui ir kryžminei patikrai naudojama deterministinė sėkla `42`, todėl paleidimas grąžina pakartojamus rezultatus.

## Sugeneruojami rezultatai

Paleidus programą su `--isvestis rezultatai_kNN`, rezultatų kataloge bus sukurti failai:

| Failas | Turinys |
|---|---|
| `A25_clean.csv` | išvalyti 25 požymių duomenys |
| `2_indeksai.csv` | mokymo, testo ir CV dalių indeksai |
| `2_klasiu_pasiskirstymas.csv` | klasių pasiskirstymas padalijimuose |
| `3_knn_cv_visi_deriniai.csv` | visų kNN hiperparametrų derinių CV rezultatai |
| `3_knn_hiperparametras.png` | pasirinkto hiperparametro įtaka CV rezultatams |
| `4_knn_klaidu_matrica.csv` | klaidų matrica lentelės pavidalu |
| `4_knn_klaidu_matrica.png` | klaidų matricos grafikas |
| `4_knn_roc_pr.png` | ROC ir PR kreivės kiekvienai klasei |
| `5_knn_klaidos.csv` | klaidingai klasifikuoti testo objektai ir jų analizė |
| `5_knn_testo_prognozes.csv` | testo objektų tikros ir prognozuotos klasės bei tikimybės |
| `6_auc.csv` | ROC-AUC ir PR-AUC klasėms |
| `6_cv_dalimis.csv` | CV rezultatų vidurkiai ir standartiniai nuokrypiai |
| `6_klasiu_rodikliai.csv` | klasių precision, recall ir F1 reikšmės |
| `6_suvestine.csv` | pradinio ir parinkto modelio galutinė suvestinė |
| `6_palyginimas.png` | CV ir testo `macro-F1` palyginimas |
| `7_aplinka.txt` | Python ir bibliotekų versijos bei paleidimo sėkla |

Atsitiktiniam miškui (`--metodai rf`) failų vardai prasideda `rf` vietoje `knn` ir papildomai sukuriami:

| Failas | Turinys |
|---|---|
| `3_rf_hiperparametras_<parametras>.png` | kitų RF hiperparametrų įtaka CV rezultatams |
| `3_rf_oob.csv`, `3_rf_oob.png` | OOB klaida pagal medžių skaičių (tik mokymo imtis) |
| `3_rf_pozymiu_svarba.csv`, `3_rf_pozymiu_svarba.png` | MDI ir permutacinė požymių svarba |

