# Dokumentace: Kámen – nůžky – papír s JetBotem

## 1. Cíl práce

Cílem bylo vytvořit systém, ve kterém robot JetBot hraje s člověkem hru kámen–nůžky–papír. Robot si gesto vybírá
náhodně, gesto hráče rozpoznává z obrazu kamery pomocí konvoluční neuronové sítě a vede skóre.
Součástí práce je vlastní sběr dat, trénink a porovnání tří modelů, podrobná analýza jejich chování
a nasazení vybraného modelu na robota. Stejnou hru lze spustit i s kamerou notebooku.

## 2. Architektura řešení

Řešení se skládá ze čtyř částí, které na sebe navazují:

1. **Sběr dat** – fotky gest z kamery JetBota (`jetbot_sber_fotek_vse_v_jednom.ipynb`) a z kamery notebooku (`rps_laptop.py collect`).
2. **Trénink a analýza** – `RPS_trenovani_a_analyza_modelu.ipynb` natrénuje tři modely na stejných datech, porovná je a exportuje do TFLite.
3. **Hra na JetBotovi** – `hra_kamen_nuzky_papir_jetbot.ipynb` načte TFLite model a řídí hru přes ovládací prvky v Jupyteru.
4. **Hra na notebooku** – `rps_laptop.py play` dělá totéž v okně OpenCV, bez robota.

Všechny části sdílejí stejnou konvenci: vstup modelu je RGB obraz 224×224 s hodnotami 0–255
(škálování je vestavěné v modelu) a třídy jsou v pořadí `kamen, nuzky, papir`.

## 3. Sběr dat

### 3.1 JetBot

Notebook spouští v jediné buňce kameru (224×224), robota, joystick a ovládací panel. Fotky se ukládají rychlostí
5 snímků/s, maximálně 500 snímků za jeden sběr, do `dataset/<třída>/`. Ukládání běží v samostatném vlákně s frontou,
aby zápis na disk nebrzdil kameru; ztracené snímky a chyby se počítají a zobrazují. Ke každému snímku se do
`dataset/dataset.csv` zapíše cesta, časová značka, pořadí a třída. Joystick umožňuje robotem během sběru pohybovat
a měnit tak úhel a pozadí. Tlačítko „Zabalit dataset.zip“ připraví data ke stažení.

### 3.2 Notebook

`rps_laptop.py collect` ukládá střed obrazu jako čtverec zmenšený na 224×224, tedy přesně to, co později vidí model.
Obraz je ve výchozím stavu zrcadlený, aby se hráč viděl přirozeně.

### 3.3 Výsledný dataset

Fotky z obou kamer byly sloučeny do jednoho datasetu o **8 068 snímcích**: kámen 2 539, nůžky 2 831, papír 2 698.
Třídy jsou přibližně vyvážené; zbývající nerovnováhu kompenzují váhy tříd při tréninku.
Kamera JetBota dává růžovější obraz a výrazné soudkové zkreslení (rybí oko). Ve sloučeném datasetu se to projevuje
dvěma vrcholy v rozložení poměru R/B. Smíchání obou zdrojů je záměrné: model se tak učí obě kamery.

## 4. Příprava dat

- Obrázky se zmenší na 224×224 a jednorázově uloží do cache (`rps_cache_224.npz`), aby opakované spuštění bylo rychlé.
- **Blokové dělení 80 / 10 / 10** (trénink 6 437, validace 820, test 811). Snímky pořízené po sobě jsou si velmi podobné.
  Kdyby se dělilo čistě náhodně, téměř stejné snímky by byly v tréninku i v testu a test by přesnost nadhodnotil.
  Soubory se proto dělí po blocích 20 sousedních snímků a celý blok skončí jen v jedné množině.
- **Augmentace** (jen při tréninku): horizontální překlopení, rotace ±10 %, zoom 20 %, posun 10 %,
  změna jasu a kontrastu ±35 % (silnější, aby model zvládal různé osvětlení).
- **Váhy tříd** podle četnosti v trénovací množině.

## 5. Modely

Všechny tři modely mají stejný vstup (0–255) a výstup (softmax přes 3 třídy), stejná data, augmentaci,
váhy tříd a stejné callbacky (early stopping podle `val_loss` s trpělivostí 4, snižování learning rate na polovinu po 2 epochách bez zlepšení).

| Model | Popis | Parametrů |
|---|---|---|
| MobileNetV2 | předtrénovaný na ImageNet, škálování na −1…1 uvnitř modelu, GAP → Dropout 0,3 → Dense | 2,26 M |
| Vlastní CNN | od nuly: 3× (Conv 3×3 + MaxPool) s 32/64/128 filtry → Flatten → Dense 128 → Dropout 0,4 → Dense | 12,9 M |
| MobileNetV3 Small | předtrénovaný na ImageNet, předzpracování vestavěné (`include_preprocessing=True`), stejná hlava jako V2 | 0,94 M |

**Postup tréninku předtrénovaných sítí** probíhá ve dvou fázích:
nejprve se se zmrazeným základem trénuje jen klasifikační hlava (Adam, lr 1e-3, až 15 epoch),
poté se odmrazí posledních 40 vrstev základu (vrstvy BatchNormalization zůstávají zmrazené) a dolaďuje se s lr 1e-5 (až 12 epoch).
Vlastní CNN se trénuje najednou (lr 1e-3, až 22 epoch).

Trénink proběhl na GPU NVIDIA RTX 4050 Laptop (TensorFlow 2.22): MobileNetV2 přibližně 6 minut, vlastní CNN 4,6 minuty,
MobileNetV3 Small 2,7 minuty.

## 6. Vyhodnocení

### 6.1 Souhrnné metriky (testovací sada, 811 snímků)

| Metrika | MobileNetV2 | Vlastní CNN | MobileNetV3 Small |
|---|---|---|---|
| Přesnost | 0,965 | 0,914 | **0,979** |
| 95% bootstrap interval | 0,953–0,978 | 0,894–0,932 | 0,967–0,988 |
| Vyvážená přesnost | 0,966 | 0,915 | **0,979** |
| Makro F1 | 0,965 | 0,913 | **0,979** |
| MCC | 0,949 | 0,872 | **0,969** |
| Cohenovo kappa | 0,948 | 0,871 | **0,969** |
| Log-loss (nižší je lepší) | 0,098 | 0,316 | **0,092** |
| Brierovo skóre (nižší je lepší) | 0,052 | 0,148 | **0,046** |
| ECE – kalibrace (nižší je lepší) | **0,008** | 0,033 | 0,029 |
| Chyby s jistotou ≥ 90 % | 0,5 % | 1,7 % | **0,4 %** |
| Přesnost bez téměř duplicitních snímků | 0,966 | 0,890 | **0,991** |

Intervaly spolehlivosti obou MobileNetů se překrývají, takže rozdíl mezi nimi v samotné přesnosti není
statisticky průkazný. Vlastní CNN je zřetelně horší.

### 6.2 Audit úniku dat

Pro každý testovací snímek se hledal nejpodobnější trénovací snímek podle 256bitového „average hash“.
**44,9 % testovacích snímků (364 z 811) má v trénovacích datech téměř identického dvojníka** (Hammingova vzdálenost ≤ 10 bitů),
i přes blokové dělení. Proto tabulka uvádí i přesnost jen na snímcích bez dvojníka. Na nich si předtrénované modely
udržely přesnost (V3 Small dokonce 99,1 %), zatímco vlastní CNN klesla na 89,0 %, což ukazuje, že se částečně
učila snímky zpaměti.

### 6.3 Kalibrace

MobileNetV2 má nejlépe kalibrovanou jistotu (ECE 0,008): když tvrdí 95 %, trefí se přibližně v 95 % případů.
Obě ostatní sítě jsou mírně přesebejisté. Pro hru je to důležité, protože práh jistoty (60 %) rozhoduje, zda se kolo započítá.

### 6.4 Odolnost vůči poruchám obrazu

Na 300 testovacích snímcích byly uměle simulovány poruchy ve čtyřech stupních závažnosti, včetně těch typických pro
kameru JetBota (růžový nádech, rybí oko). Průměrná přesnost přes stupně 1–4:

| Porucha | MobileNetV2 | Vlastní CNN | MobileNetV3 Small |
|---|---|---|---|
| Ztmavení | **92 %** | 69 % | 86 % |
| Nízký kontrast | **93 %** | 64 % | 84 % |
| Rozostření | 78 % | 69 % | **87 %** |
| Šum | 65 % | 60 % | **77 %** |
| JPEG komprese | 78 % | **88 %** | **88 %** |
| Růžový nádech | **96 %** | 57 % | **96 %** |
| Rybí oko | 84 % | 37 % | **88 %** |

Předtrénované sítě jsou výrazně odolnější. Vlastní CNN prakticky selhává při zkreslení typu rybí oko (37 %),
což je pro nasazení na JetBotovi zásadní slabina.

### 6.5 Další analýzy

- **Matice záměn a metriky po třídách** ukazují, které dvojice gest se zaměňují.
- **ROC křivky** (jedna třída proti ostatním) hodnotí rozlišovací schopnost nezávisle na prahu.
- **Embeddingy (PCA → t-SNE)** s umělými snímky bez gesta: silhouette tříd je nízká u všech modelů
  (0,09 / 0,17 / 0,12 pro V2 / CNN / V3 Small), protože poslední vrstvy mají vysokou dimenzi a rozdělení tříd dělá až klasifikátor.
- **Korelační matice** (Spearman) mezi vlastnostmi snímku a chováním modelů: jistota obou MobileNetů klesá s ostrostí
  snímku (r ≈ −0,4), jistota vlastní CNN roste s poměrem R/B (r = +0,32), tedy závisí na barevném nádechu kamery.
- **Nejjistější chyby** a **okluzní mapy** ukazují, na kterou část obrazu se model při rozhodování dívá
  (žádoucí je ruka, ne pozadí).

Všechny grafy a tabulky se ukládají do `results/` (např. `metriky_podrobne.csv`, `souhrn_modelu.csv`).

## 7. Export a nasazení

Všechny modely se převádějí do TFLite a ověřuje se shoda predikcí s Keras verzí na 50 snímcích:

| Model | Velikost TFLite | Shoda s Keras | Čas na snímek (CPU PC) |
|---|---|---|---|
| MobileNetV2 | 8,9 MB | 100 % | 5,6 ms |
| Vlastní CNN | 51,8 MB | 100 % | 19,8 ms |
| MobileNetV3 Small | 3,8 MB | 98 % | 1,3 ms |

Na JetBotovi běží Python 3.6.9 a TensorFlow 1.15.2 (balík `tflite_runtime` není k dispozici, používá se `tf.lite.Interpreter`).
Jedna predikce MobileNetV2 tam trvá přibližně 150 ms.

### Předzpracování na JetBotovi

Herní notebook před predikcí z obrazu kamery:
1. vyřízne střed (70 % obrazu), čímž omezí okraje nejvíc zasažené rybím okem,
2. zmenší výřez na 224×224,
3. vyrovná barvy metodou „gray world“ (průměry kanálů R, G, B se srovnají), čímž potlačí růžový nádech.

Druhý náhled vedle kamery ukazuje přesně ten obraz, který dostává model.
Kalibrační buňka porovná tři varianty škálování vstupu; pro modely tohoto projektu je správně `SCALE = "none"`.

## 8. Logika hry

1. Po stisku tlačítka (nebo mezerníku) si robot **nejdřív** náhodně zvolí gesto, takže nemůže reagovat na hráče.
2. Odpočet 3–2–1 (po 0,8 s), pak výzva „Ukaž gesto!“.
3. Pořídí se 8 snímků po 80 ms, jejich pravděpodobnosti se zprůměrují a vybere se nejpravděpodobnější třída.
4. Je-li průměrná jistota pod 60 %, kolo se nepočítá a hráč je vyzván k opakování.
5. Jinak se podle pravidel (kámen > nůžky > papír > kámen) přičte bod hráči, robotovi, nebo remíza.

Mimo kolo běží živý náhled „Vidím: …“, který několikrát za sekundu ukazuje, co model právě rozpoznává.
Obě verze hry (JetBot i notebook) používají stejnou logiku i parametry.

## 9. Závěr

Nejlepším modelem pro nasazení je **MobileNetV3 Small**: má nejvyšší přesnost (97,9 %, bez duplicitních snímků 99,1 %),
je nejmenší (0,94 M parametrů, 3,8 MB) a nejrychlejší a nejlépe snáší poruchy typické pro kameru JetBota.
MobileNetV2 je téměř stejně přesný a má nejlépe kalibrovanou jistotu. Vlastní CNN natrénovaná od nuly je výrazně horší,
hůř zobecňuje a na zkreslený obraz z JetBota je nevhodná. Výsledky potvrzují výhodu přenosu učení (transfer learning)
při omezeném množství vlastních dat.

### Omezení a možná rozšíření

- Téměř polovina testovacích snímků má v tréninku podobného dvojníka; spolehlivější test by vyžadoval data
  nasbíraná v jiném sezení, jiným člověkem nebo na jiném místě.
- MobileNetV3 Small používá operaci hard-swish, kterou starší TFLite runtime na JetBotovi (TF 1.15) nemusí podporovat.
  Pokud se model nenačte, je nutné použít MobileNetV2 nebo aktualizovat runtime.
- Model nemá třídu „žádné gesto“; snímek bez ruky zařadí do některého gesta. Práh jistoty to zmírňuje, ale nevyřeší.
- Rozšíření: třída „nic“, kvantizace modelu (int8) pro rychlejší běh na robotovi, reakce robota pohybem na výsledek kola.
