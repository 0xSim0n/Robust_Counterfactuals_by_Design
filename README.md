# Przeżywalność kontrfaktów DiCE w uczeniu przyrostowym

Eksperyment: klasyfikator uczy się online ze strumienia (River), DiCE generuje kontrfakty, a my mierzymy, jak długo pozostają prawdziwe przy douczaniu modelu i dryfie pojęć — oraz czy da się je wydłużyć, zmieniając tylko wyjście klasyfikatora widziane przez DiCE (bez zmian w samym DiCE).

## Struktura

```
icf/              pakiet: strumienie, modele, DiCE, protokół, miary, wykresy
experiments/      run_models.py | run_dice.py | run_robust.py
tests/            test_icf.py
results/          tabele, CSV i wykresy z pełnego przebiegu
```

## Uruchomienie

Python ≥ 3.10 (sprawdzane na 3.12):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install -e ".[dev]"

.venv\Scripts\python -m pytest
.venv\Scripts\python experiments\run_models.py   [--quick] [--workers 10]
.venv\Scripts\python experiments\run_dice.py     [--quick] [--workers 10]
.venv\Scripts\python experiments\run_robust.py   [--quick] [--workers 10]
```

`--quick` = 1 ziarno i mniej zapytań; zapis do `results/<nazwa>_quick/` (nie nadpisuje pełnych wyników).

Pełny przebieg (5 ziaren, 30 zapytań na kierunek) na ~10 procesach: ok. 30 minut.

## Wyniki (skrót)

Pełne tabele i wykresy są w `results/`. Najważniejsze pliki:

| Plik | Zawartość |
|---|---|
| `results/models/accuracy_summary.md` | dokładność modeli |
| `results/dice/summary.md` | przeżywalność zwykłego DiCE |
| `results/robust/summary.md` | modyfikacje klasyfikatora |
| `results/robust/frontier_gain.md` | zysk względem samego progu τ przy tym samym koszcie L1 |

Główne wnioski:

1. Zwykłe kontrfakty DiCE żyją krótko także bez dryfu — głównie przez drgania granicy douczanego modelu.
2. Najsilniejsza dźwignia to próg pewności τ (kosztem większej odległości od zapytania).
3. Przyrostowy Dual Boundary (IDB) i konsensus ARF wydłużają życie; względem samego τ zysk jest wyraźny głównie dla IDB-dir przy gładkiej LR z trwałym kierunkiem zmiany granicy oraz (słabiej) dla konsensusu ARF na własnych strumieniach.

## Licencja

MIT — zob. `LICENSE`.
