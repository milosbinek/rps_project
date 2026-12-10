# Kámen – nůžky – papír s JetBotem

Semestrální práce do předmětu AP2. Robot JetBot (nebo kamera notebooku) hraje s člověkem kámen–nůžky–papír:
robot si náhodně zvolí gesto, kamerou rozpozná gesto hráče pomocí konvoluční neuronové sítě a připíše bod
hráči, robotovi, nebo nikomu (remíza).

Podrobný popis řešení, datasetu a výsledků je v [docs/DOKUMENTACE.md](docs/DOKUMENTACE.md).

## Co projekt obsahuje

| Soubor | K čemu slouží | Kde běží |
|---|---|---|
| `jetbot_sber_fotek_vse_v_jednom.ipynb` | Sběr trénovacích fotek kamerou JetBota, ovládání robota joystickem | JetBot (Jupyter) |
| `rps_laptop.py` | Sběr fotek i hra s kamerou notebooku (bez JetBota) | Windows / Linux |
| `Trénování neuronky/RPS_trenovani_a_analyza_modelu.ipynb` | Trénink tří modelů, jejich porovnání a export do TFLite | PC s GPU / Colab |
| `hra_kamen_nuzky_papir_jetbot.ipynb` | Samotná hra na JetBotovi | JetBot (Jupyter) |
| `Trénování neuronky/rps_MobileNetV3Small.keras` / `.tflite` | Natrénovaný model (doporučený) | – |

## Výsledky v kostce

Testovací sada: 811 snímků (z celkem 8 068).

| Model | Parametrů | Přesnost (95% CI) | Přesnost bez téměř duplicitních snímků | TFLite |
|---|---|---|---|---|
| MobileNetV2 (předtrénovaný) | 2,26 M | 96,5 % (95,3–97,8) | 96,6 % | 8,9 MB |
| Vlastní CNN (od nuly) | 12,9 M | 91,4 % (89,4–93,2) | 89,0 % | 51,8 MB |
| **MobileNetV3 Small** (předtrénovaný) | **0,94 M** | **97,9 % (96,7–98,8)** | **99,1 %** | **3,8 MB** |

MobileNetV3 Small je nejpřesnější, nejmenší a nejrychlejší, a navíc nejodolnější vůči poruchám obrazu, proto je doporučeným modelem.

## Instalace

Projekt používá [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/milosbinek/rps_project
cd rps_project
uv sync
```

Bez uv stačí `pip install tensorflow opencv-python numpy` (pro trénovací notebook navíc `pandas seaborn scikit-learn matplotlib`).

## Použití

### Hra s kamerou notebooku

```bash
python rps_laptop.py play --model "Trénování neuronky/rps_MobileNetV3Small.tflite"
```

Ovládání: **mezerník** = hrát kolo, **R** = vynulovat skóre, **Q / Esc** = konec.
Další volby: `--camera 1` (jiná kamera), `--threshold 0.6` (minimální jistota), `--frames 8` (počet průměrovaných snímků), `--no-mirror`.

Na Windows spouštěj skript přímo ve Windows, ne ve WSL (kamera se do WSL2 běžně nepředává).

### Sběr vlastních fotek notebookem

```bash
python rps_laptop.py collect --data dataset_laptop
```

Klávesy **1 / 2 / 3** volí třídu (kámen / nůžky / papír), **mezerník** spustí a zastaví nahrávání (5 snímků/s), **Q** ukončí.
Ukládá se střed obrazu jako čtverec 224×224 do `dataset_laptop/<třída>/`.

### Sběr fotek na JetBotovi

Otevři `jetbot_sber_fotek_vse_v_jednom.ipynb` a spusť jedinou buňku. Na gamepadu stiskni libovolné tlačítko, vyber třídu a použij START / STOP SBĚRU.
Pozor: po zapnutí joystick okamžitě ovládá motory. Před zavřením notebooku stiskni **VYPNOUT VŠE**.

### Trénink

1. Fotky z obou zdrojů dej do jedné složky s podsložkami `kamen`, `nuzky`, `papir`.
2. V notebooku `RPS_trenovani_a_analyza_modelu.ipynb` nastav `DATASET_PATH` na tuto složku.
3. Spusť všechny buňky. Modely (`.keras`, `.tflite`), grafy a tabulky se uloží do `DATASET_PATH` a `DATASET_PATH/results/`.
   Přepínačem `TRAIN` lze trénink přeskočit a jen znovu spustit analýzu nad uloženými modely.

### Hra na JetBotovi

1. Nahraj `.tflite` model do stejné složky jako `hra_kamen_nuzky_papir_jetbot.ipynb`.
2. V buňce 2 nastav `MODEL_PATH`. `SCALE` nech `"none"` (škálování vstupu je součástí všech modelů).
3. Spouštěj buňky shora dolů a hraj tlačítkem **Hrát kolo**. Na konci uvolni kameru poslední buňkou.

## Třídy

Pořadí tříd je ve všech skriptech stejné: `0 = kámen, 1 = nůžky, 2 = papír`.
