# DTMM 4 laboratorinis darbas

Šis projektas klasifikuoja plieno plokščių defektus iš `A25.csv` duomenų failo, naudodamas 25 pradinius požymius.
Programa valdo duomenis, padalija juos į mokymo ir testo imtis, atrenka geriausius kNN hiperparametrus kryžmine patikra ir sukuria klasifikavimo rezultatus bei grafikus.

Šiuo metu įgyvendintas kNN (`k` artimiausių kaimynų) klasifikatorius.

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

- `a25_klasifikavimas.py` – pagrindinė klasifikavimo programa
- `A25.csv` – originalūs duomenys
- `A25_clean.csv` – išvalyti duomenys
- `A25_normuotas.csv` – papildomas normuotų duomenų failas
- `rezultatai_kNN/` – sugeneruoti rezultatai, lentelės ir grafikai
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

## Paleidimas

Pagrindinė komanda:

```powershell
python a25_klasifikavimas.py A25.csv --isvestis rezultatai_kNN
```

Jei parinktis `--isvestis` nepateikiama, rezultatai bus įrašomi į numatytą `rezultatai_knn` katalogą:

```powershell
python a25_klasifikavimas.py A25.csv
```

Norint vykdyti tik kNN modelį (tai ir yra numatytoji programa), galima nepateikti papildomų parinkčių:

```powershell
python a25_klasifikavimas.py A25.csv
```

### Komandos argumentai

- `duomenys` – privalomas CSV failo kelias, pvz. `A25.csv`.
- `--isvestis` – katalogas sugeneruotiems rezultatams įrašyti. Numatytoji reikšmė: `rezultatai_knn`.
- `--metodai` – pasirenkami klasifikatoriai. Šiuo metu palaikoma reikšmė: `knn`.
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
6. Vykdoma kNN hiperparametrų paieška pagal `macro-F1`.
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

## kNN hiperparametrai

GridSearchCV tikrina šias parinktis:

- kaimynų skaičius `k`: 1, 3, 5, 7, 9, 11, 13, 15, 17, 21, 25, 31;
- svorius: `uniform` arba `distance`;
- atstumą: Manhattan (`p=1`) arba Euclidean (`p=2`);
- mastelio keitimą: `passthrough`, Robust, Standard arba MinMax;
- dydžio požymių logaritminę transformaciją.

Pagrindinė metrika yra `macro-F1`. Taip visos klasės įvertinamos vienodai, neatsižvelgiant tik į objektų skaičių klasėse.

## Šiuo metu sugeneruoti rezultatai

Išsaugotame paleidime geriausias kNN modelis parinktas su:

- `n_neighbors=3`
- `p=1`
- `weights=distance`
- be dydžio požymių logaritminės transformacijos
- `RobustScaler`

Jo rezultatai:

| Rodiklis | 5 dalių CV | Testas |
|---|---:|---:|
| macro-F1 | 0.804492 | 0.809058 |
| Balanced accuracy | – | 0.809524 |
| Accuracy | – | 0.809524 |

Pilną informaciją galite peržiūrėti `rezultatai_kNN/6_suvestine.csv` ir `rezultatai_kNN/6_klasiu_rodikliai.csv`.
