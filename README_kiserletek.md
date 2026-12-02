# Kísérletek: energiatudatos LLM-elhelyezés (állapot: 2026-12-02 15:10)

Ez a dokumentum a „Let Sleeping GPUs Lie” poszterhez (BME-TMIT) futó kísérleteket foglalja össze:
- mi történt eddig és mit változtattunk a kódon;
- hol mi fut;
- milyen eredményt várunk, és hogyan kell feldolgozni;
- milyen kérdésekre keresünk választ.

A projekt általános leírása a `README.md`-ben van.

> **Fontos:** a lent felsorolt kódváltozások **nincsenek commitolva**. A munkapéldány a laptopon van (`~/optimus23579`), és rsync-kel került fel mindkét szerverre.

---

## 1. Kiindulás: mi volt

**A kérdés.** Hogyan osszuk el az LLM-kéréseket egy vegyes GPU-flottán úgy, hogy kevés energiát fogyasszunk, de a válaszidő a határidő (D) alatt maradjon? A tétlen GPU altatható, de az ébresztésnek ára van: idő és energia.

**Szimulátor.** C++20 + LibTorch, folytonos kötegelés (continuous batching), szemi-MDP jutalom.
- **Flotta:** 2 kicsi, 2 közepes és 1 nagy GPU. A modellek paramétereit valós Ollama-mérésekből kalibráltuk.
- **Érkezés:** Poisson-folyamat λ kérés/s intenzitással, vagy hirtelen terhelési csúcsokkal (MMPP-2).
- **Határidő:** D = 3 s.
- **Jutalom** (`energy` profil):
  - energia: w_e = 1/J (= 3600 1/Wh);
  - válaszidő: w_T = 0,05 1/s;
  - minőségveszteség: w_q = 0,3;
  - minőségküszöb: q̲ = 0,6, alatta ρ = 50 büntetés.

**Eddigi eredmények (rögzített, kis modell, csak GPU-választás):**

| Kérdés | Eredmény |
|---|---|
| Miért 0 a határidő-túllépés? | p95 ≤ 0,5 s ≪ 3 s. Kis terhelésen a határidő nem éles korlát, ezért kellett stresszteszt. |
| A flotta kapacitása | ≈ 500 kérés/s. Fölötte minden stratégia túllépi a határidőt: 600-nál kb. 40 %, 1000-nél kb. 80 %, 2000-nél kb. 90 %. |
| Mi volt a baj a DQN-nel? | A maszk nem nézte a szabad KV-helyet. Javítás: határidő- és KV-kapacitás-maszk, időalapú diszkont (β = 0,641 1/s). |
| Energia, λ = 12,5 / 50 / 100 / 300 (mWh/kérés) | Aktív-GPU-először (AGF): 6,42 / 1,96 / 1,12 / 0,88. DQN: 6,83 / 2,54 / 1,49 / 1,01. A heurisztika 6–33 %-kal jobb. |
| λ ≥ 400 | Minden stratégia ≈ 1,0 mWh/kérésnél van. Ez fizikai alsó határ, nem hiba: a flotta végig telített. |
| Legkevésbé terhelt GPU | 400-nál 13 %, 500-nál 28 % határidő-túllépés; a többi stratégia ≈ 0 %. |
| Hibrid DQN (7. akció = AGF) | Nem jobb az AGF-nél, legjobb esetben eléri. **A szűk keresztmetszet a tanulás, nem az akciótér.** |
| Latency-kompromisszum | Az AGF ≈ +50 ms átlagos válaszidőért ≈ 40 %-kal kevesebb energiát fogyaszt, mint a „legkorábbi befejezés”. |
| A jutalom súlyai | Energiadominánsak: a latency-tag kb. 200-szor kisebb az energiatagnál. |
| Minőség | Rögzített modellnél minden stratégiánál azonos (≈ 0,66), tehát **nem mérik**. Ezért kell a modellválasztás. |

---

## 2. Mit csináltunk a kódon

| Terület | Változás | Hol |
|---|---|---|
| Terhelési csúcsok | MMPP-2 (`BurstProfile`), az átlagos λ-t megtartja; `--bursts P F S` | `domain.*`, `benchmark_main.cpp` |
| DQN-maszk | Szabad KV-hely is kell (`--mask-free-slot`) | `learning.cpp` |
| Hibrid akció | Az AGF mint külön akció (`--hybrid-actions`) | `learning.cpp`, `allocators.cpp` |
| **Modellválasztás** | `joint_routing` konfiguráció, részletek lent | `learning.cpp`, `benchmark_main.cpp` |
| Modellváltás | A latency-becslő megvárja, amíg a GPU másik modellje kiürül | `predict_fixed_model_latency` |
| Új heurisztikák | `small_agf`, `medium_agf`, `large_agf`, `quality_agf`, `quality_earliest`, részletek lent | `ModelRuleAllocator` |
| Új metrikák | Minőség, a küszöb alatti válaszok aránya, modellarány | JSON: `quality_violation_rate`, `model_share` |
| Minőségküszöb | `--min-quality Q` | `benchmark_main.cpp` |
| **DQN-bővítések** | Kapcsolók: `--dueling`, `--n-step N`, `--per`, `--quantiles N`, `--teacher-episodes K [--cql-alpha A]` | `learning.cpp` |
| ETA | `PROGRESS` sorok a kimenetben; `tools/slurm/sweep_eta.py` | lásd 4. fejezet |
| SLURM | Gépfüggetlen beküldő szkript; feladatonkénti változatok (`VARIANTS`); `STREAM_S`; `MAX_PARALLEL` | `tools/slurm/` |
| Feldolgozás | `tools/analysis/summarize_sweep.py` | lásd 5. fejezet |

**A modellválasztás (`joint_routing`) részletei:**
- Három modell: SmallLM (llama3.2:1b, képesség 0,35), MediumLM (3b, 0,65), LargeLM (8b, 0,95).
- A DQN 21 akcióból választ: 3 modell × 6 GPU-csoport, plusz modellenként egy AGF-akció.
- A modellek mind 3 s-os határidőt kapnak.

**Az új heurisztikák:**
- `small_agf`, `medium_agf`, `large_agf`: mindig az adott modell, AGF-elhelyezéssel.
- `quality_agf`: a legkisebb modell, amelynek minősége ≥ q̲, AGF-elhelyezéssel.
- `quality_earliest`: ugyanez a modellszabály, legkorábbi befejezés szerinti elhelyezéssel.

**A DQN-bővítések** (mindegyik a maszkolt Double DQN-re épül):

| Kapcsoló | Mit csinál |
|---|---|
| `--dueling` | Külön tanulja az állapot értékét, V(s)-t, és az akciók közti különbséget, A(s,a)-t. |
| `--n-step N` | N lépéses szemi-MDP hozam: Σ_j (Π_{i<j} γ_i) r_j. |
| `--per` | Prioritásos visszajátszás: α = 0,6, β 0,4-ről 1-re nő. |
| `--quantiles N` | QR-DQN: a hozam N kvantilisét tanulja, kvantilis Huber-veszteséggel. |
| `--teacher-episodes K` | Az első K epizódban a `quality_agf` (egymodelles módban az AGF) dönt, a DQN a döntéseiből tanul CQL-taggal. Utána online finomhangolás ε = 0,05-ről. |

**Ellenőrzés:**
- 94 egységteszt, mind átmegy.
- A régi, egymodelles eredmények bitre azonosak a változtatás előttivel.
- Ugyanaz a futás **ie350-en és ethnode-on bitre azonos** (a DQN tanítását is beleértve), ezért a két gép eredményei keverhetők.
- A macOS-es laptop eredményei a szerverekkel **nem** keverhetők: eltér a véletlenszám-eloszlások implementációja.

---

## 3. Hol mi fut

### Gépek

| Gép | Elérés | Kód | Erőforrás | SLURM |
|---|---|---|---|---|
| ie350-gpu | `ssh ie350` | `~/lbence/optimus23579` | 8 CPU, 30 GB | `gpu` partíció, `--account=hallgatok --qos=hallgato_qos`. A szkript ezt magától beállítja. |
| ethnode | `ssh ethnode` | `~/optimus23579` | 16 szál = 8 mag, 46 GB | `debug` partíció, legfeljebb 6 óra |

Az `ethnode` és `ie350` SSH-aliasokat a saját `~/.ssh/config` fájlban kell beállítani (`HostName`, `Port`, `User`); a címek szándékosan nincsenek a repóban.

**Buildek:**
- **ie350:**
  - `build-cpu`: eredeti kód;
  - `build-hybrid`: + hibrid akció;
  - `build-joint`: + modellválasztás.
- **ethnode:**
  - `build-joint`: modellválasztás + `--min-quality`;
  - `build-ext`: + DQN-bővítések;
  - fordítás: `~/.local/bin/cmake`, `g++-11`.

### Jobok

| Job | Gép | Név / kimenet (`benchmarks/…`) | Beállítás | Feladat | Állapot (15:10) |
|---|---|---|---|---|---|
| 257 | ie350 | `load-sweep` | egymodelles, λ = 12,5…2000 | 45 | ✅ kész; helyben: `benchmarks/remote/load-sweep` |
| 266 | ie350 | `hybrid-sweep` | + `--hybrid-actions` | 45 | ✅ kész; helyben: `benchmarks/remote/hybrid-sweep` |
| 349 | ie350 | `joint-sweep` | `joint_routing`, q̲ = 0,6, λ = 12,5…1000 | 30 | fut, becsült vége ≈ 15:30 |
| 58 | ethnode | `quality-sweep` | `joint_routing`, q̲ = 0,5…0,9, λ = 50/100/300/500 | 60 | fut, becsült vége ≈ 15:25 |
| 63 | ethnode | `bursty-sweep` | egymodelles, terhelési csúcsok (8λ az idő 10 %-ában, 2 s-ig), 60 s-os folyamok, λ = 12,5…300 | 18 | fut, becsült vége ≈ 15:15 |
| 88 | ethnode | `dqn-variants` | `joint_routing`, 5 DQN-változat × λ = 50/100/300/500 | 60 | vár a magokra, becsült vége ≈ 16:30–16:40 |

**A `dqn-variants` öt változata:**
1. alap (maszkolt Double DQN + hibrid akciók);
2. `--dueling`;
3. Rainbow-lite: `--dueling --n-step 3 --per`;
4. QR: a Rainbow-lite `--quantiles 32`-vel;
5. tanár + CQL: a Rainbow-lite `--teacher-episodes 15`-tel.

**Közös beállítás minden feladatban:**
- 3 tanítási seed: 42, 43, 44;
- 5 kiértékelő folyam, egyenként 10 s (a `bursty-sweep`-ben 60 s);
- 150 epizód, ha λ ≤ 50, egyébként 50.

Egy feladat kb. 130 MB memóriát használ, a kérés 320 MB. Az ethnode-on egyszerre legfeljebb 8 feladat fut, mert minden feladat egy teljes fizikai magot kap.

### Állapot és ETA

```bash
# a szerveren, a kód könyvtárában:
python3 tools/slurm/sweep_eta.py benchmarks/<név>              # egyszeri becslés
python3 tools/slurm/sweep_eta.py benchmarks/<név> --watch 300  # 5 percenként frissül
squeue -u $USER                                                # SLURM-állapot
tail -f logs/<név>_<jobid>_<feladat>.out                       # egy feladat PROGRESS sorai
```

Az ETA a futó feladatok saját becsléséből és egy kalibrált lépésköltségből számol: c = a + b·λ, DQN-változatonként külön szorzóval. Ehhez hozzáveszi a várakozó feladatok ütemezését a szabad magokra. A becsült befejezés az `benchmarks/<név>/eta.txt` fájlba is kiíródik.

### Új sweep beküldése

```bash
CONFIG=joint_routing BIN=./build-ext/llm_benchmark EXTRA_ARGS=--hybrid-actions \
VARIANTS="--min-quality 0.6;--min-quality 0.8" STREAM_S=10 MAX_PARALLEL=8 JOB_NAME=valami \
tools/slurm/submit_load_sweep.sh benchmarks/valami 500 300 100
```

- `VARIANTS`: pontosvesszővel elválasztott kapcsolókészletek. Minden változat saját könyvtárba kerül, például `r300_min_quality_0.8`.
- `EXTRA_ARGS`: minden feladatra vonatkozó kapcsolók.
- A tanítási seedek 42, 43 és 44, ez a szkriptben rögzített.

---

## 4. Milyen eredményeket várunk

| Sweep | Hipotézis / várható eredmény | Mire kell a poszteren |
|---|---|---|
| `bursty-sweep` | A Legkevésbé terhelt a csúcsok alatt is túllépi a határidőt (laptopon 12–35 % volt); a többi ≈ 0 %. Az energiasorrend nem változik. | A táblázat „Csúcsokkal” oszlopa és a csúcsterheléses görbe. |
| `joint-sweep` | Három irányú kompromisszum. `small_agf`: legolcsóbb, de ≈ 42 % a küszöb alatt. `large_agf`: legjobb minőség, de hamar túlterhel (700-nál a p95 137 s). `medium_agf`: kevés modellváltás, jó egyensúly. A DQN kis terhelésen versenyképes lehet. | Energia–minőség–latency görbék a terhelés függvényében. |
| `quality-sweep` | A q̲ növelésével nő az energia; a `quality_agf` egyre többször választ közepes vagy nagy modellt. Kérdés, van-e q̲, ahol a DQN jobb. | **Energia–minőség Pareto-görbe** stratégiánként. |
| `dqn-variants` | A Rainbow-elemek (n-lépés, PER) és a tanár csökkentik a seedek közti szórást, és közelítenek a heurisztikához vagy meghaladják. A QR-DQN a p95-ön segíthet. | Melyik DQN kerüljön a poszterre (csak a végső módszer, lásd a megjegyzést). |

A `joint-sweep` első, túlterhelt pontjai (λ = 700/1000) már megvannak. Mindenki túllépi a határidőt. A DQN főleg kis modellt választ: 1,1 mWh, de 38–40 % a küszöb alatt, ami még nem jó kompromisszum.

---

## 5. Feldolgozás

**1. Letöltés a laptopra:**

```bash
cd ~/optimus23579
rsync -az ie350:lbence/optimus23579/benchmarks/joint-sweep/   benchmarks/remote/joint-sweep/
rsync -az ethnode:optimus23579/benchmarks/quality-sweep/            benchmarks/remote/quality-sweep/
rsync -az ethnode:optimus23579/benchmarks/bursty-sweep/             benchmarks/remote/bursty-sweep/
rsync -az ethnode:optimus23579/benchmarks/dqn-variants/             benchmarks/remote/dqn-variants/
```

**2. Összesítés:**

```bash
python3 tools/analysis/summarize_sweep.py benchmarks/remote/<név> --csv <név>.csv
```

- **Egy sor:** (λ, változat, stratégia).
- **Oszlopok:**
  - energia mWh/kérésben, a DQN-nél a 3 seed átlaga és min–max sávja;
  - átlagos minőség;
  - a q̲ alatti válaszok aránya (%);
  - átlagos és p95 válaszidő (s);
  - határidő-túllépés (%);
  - modellarány kicsi/közepes/nagy.
- **Átlagolás:** a heurisztikák egy fájlból jönnek, mert nem függenek a DQN seedjétől. A DQN a 3 seed átlaga.
- **Ellenőrzés:** az összesítő a `load-sweep`-en ugyanazt adja, mint a poszter (például λ = 100: AGF 1,12, DQN 1,49 mWh).

**3. Poszterábrák** (`~/Downloads/llm_poster`, XeLaTeX + pgfplots):
- `figures/energy_vs_load.csv`: oszlopok `rate`, stratégiák, `dqn_min`, `dqn_max`, mWh-ban;
- `figures/miss_vs_load.csv`: határidő-túllépés %-ban.

Új ábra (energia–minőség Pareto, csúcsterheléses görbe) a fenti CSV-kből készíthető, de **csak görbe lehet, oszlopdiagram nem**.

**A poszter szabályai:**
- mértékegység W, Wh vagy mWh, **J soha**;
- csak a végső módszer szerepel, régi DQN-változat nem;
- az elnevezés „határidő-túllépés”;
- minden szimbólum definiálva van.

---

## 6. Kérdések, amelyekre választ keresünk

1. **Megveri-e valamelyik DQN a heurisztikákat**, és ha igen, milyen terhelésen és minőségküszöbnél?
   - Rögzített modellnél eddig nem: az AGF 6–33 %-kal jobb.
2. **Mi korlátozza a DQN-t:** a tanulás (zaj, késleltetett ébredési költség, nagy seed-szórás) vagy az akciótér?
   - A hibrid kísérlet szerint a tanulás.
   - A `dqn-variants` sweep ezt célzottan teszteli: n-lépés, PER, Dueling, QR, tanár + CQL.
3. **Hogyan néz ki az energia–minőség–latency kompromisszum**, ha a modell is választható?
   - Melyik stratégia van a Pareto-fronton λ és q̲ függvényében?
   - Mennyibe kerül a modellváltás?
4. **Mennyire robusztus a sorrend hirtelen terhelési csúcsok mellett**, és teljesül-e a határidő?
5. **Mennyibe kerül a minőség:** hány mWh/kérés egy 0,1-es minőségküszöb-emelés?
6. **Elég-e a 3 seed?** A DQN-nél a futásonkénti szórás nagy. Ha a különbségek a szóráson belül vannak, 10 seeddel újra kell futtatni.

**További lehetséges sweepek:**
- határidő-sweep (D = 0,5…5 s);
- az ébredési költség érzékenysége (×0,5 / ×2), mert ez becsült érték;
- 10 seedes megerősítés a kiválasztott pontokon.

---

## 7. Buktatók, tanulságok

- **macOS és Linux eredmény nem keverhető** egy ábrán: más a véletlenszám-implementáció. Az ie350 és az ethnode viszont bitre azonos.
- **Memóriakérés:** az ie350-en egy másik felhasználó 28 GB-ot foglalhat. A 3 GB-os kérésünk emiatt nem indult el, ezért lett 320 MB (a tényleges használat ≈ 130 MB).
- **ethnode:** egy feladat = egy fizikai mag (2 szál), tehát egyszerre legfeljebb 8 feladat fut. A gépen blokklánc-szolgáltatások is futnak (lighthouse, reth, clickhouse). Egy job legfeljebb 6 óra lehet.
- **zsh:** helyi tesztnél a `$V` változóban lévő kapcsolók nem bomlanak szét, `${=V}` kell. A SLURM-szkriptek bash-ben futnak, ott ez nem gond.
- **rsync:** zárd ki a `.venv`, `build*`, `benchmarks`, `.conda` és `logs` könyvtárat. A laptop macOS-es `.venv`-je egyszer véletlenül felment, és törölni kellett.
- **Jutalomsúlyok:** az `energy` profilban a latency gyakorlatilag nem számít, csak a határidő-maszkon keresztül. A kompromisszum-elemzéshez ezt külön kell kezelni: Pareto-front vagy korlátos optimalizálás.
