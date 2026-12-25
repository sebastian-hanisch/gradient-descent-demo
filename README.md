# Gradientenabstieg – der erste Schritt bergab – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-gradient-descent-demo.streamlit.app/)**

Erste Demo der Konzepte zur **nichtlinearen Optimierung** im Portfolio von
[Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning.
Um eine glatte Funktion zu minimieren, ohne mehr über sie zu wissen als ihren Gradienten: gehe
immer entlang des **negativen Gradienten** (Cauchy 1847) – bergab, so lange bis sich nichts mehr
bessert. Wie schnell das geht, hängt stark davon ab, wie **schlecht konditioniert** die Funktion
ist und wie die **Schrittweite** gewählt wird – beides hier selbst gemessen statt nur behauptet.

**Einordnung in die Konzepte zur nichtlinearen Optimierung:**

```
Gradientenabstieg (Ausgangspunkt)                [DIESE DEMO]
 └─ Newton-Verfahren                             [gebaut]
      └─ Quasi-Newton (BFGS/L-BFGS)               [gebaut]
           └─ Lagrange-Multiplikatoren/KKT        [gebaut]
                ├─ Straf-/Barriere-Verfahren      [gebaut]
                └─ SQP                            [gebaut]
                     └─ Innere-Punkte-Verfahren   [gebaut]
 └─ Stochastische Gradientenverfahren             [gebaut, zweiter Ast]
```

**Ergebnis in Kürze:** Bei exakter Liniensuche auf einer Quadratik mit Konditionszahl $\kappa$
sagt die klassische Theorie eine Konvergenzrate von höchstens $\left(\frac{\kappa-1}{\kappa+1}\right)^2$
je Schritt voraus (Kantorowitsch-Schranke, siehe Literatur). Die hier gemessene Rate bleibt bei **jeder** geprüften
Konditionszahl ($\kappa=2,10,50,200$) unter dieser Schranke – die Theorie hält, ist aber (wie die
Novikoff-Schranke in der Perceptron-Demo) ein gültiges, aber grobes Worst-Case-Versprechen. Die
Rate ist das geometrische Mittel der Funktionswert-Verhältnisse in den ersten Schritten (Fenster von höchstens 50 Funktionswerten); alle Messreihen nutzen Zufalls-Seed 0.
Bei fester Schrittweite liegt die Divergenzschwelle auf einer Quadratik theoretisch bei genau $\eta=2/\lambda_{\max}$; gemessen ist sie zwischen dem 0,99- und dem 1,01-fachen davon eingeklammert:
knapp darunter ($\eta=0{,}099$) nähert sich der Abstieg dem Minimum (wenn auch langsam: $f=2{,}56\cdot10^{-3}$
nach 200 Schritten), knapp darüber ($\eta=0{,}101$) wächst $f$ in 200 Schritten auf $2{,}28\cdot10^{4}$, und bei
$\eta=0{,}110$ explodiert es auf $3{,}90\cdot10^{32}$. Backtracking
(Armijo) braucht dagegen bis $\kappa=500$ weniger als die halbe Iterationszahl
der klassischen "sicheren" festen Schrittweite $1/\lambda_{\max}$ – und ist bei $\kappa=500$ und
$\kappa=2000$ der einzige der beiden Modi, der innerhalb des Budgets wirklich konvergiert (bei
$\kappa=2000$ braucht Backtracking 1.896 Schritte; die feste Schrittweite steht nach 2.000 Schritten noch bei $f=1{,}03\cdot10^{-2}$, wie viele sie bräuchte, ist nicht gemessen).

## Warum dieses Problem

Mindestens vier bestehende Demos in diesem Portfolio rufen `scipy.optimize.minimize`
(SLSQP/trust-constr) als Black-Box-Löser auf – `truss-sizing-demo`, `truss-shape-demo`,
`slow-steaming-demo`, `nutrition-demo` –, ohne das Verfahren dahinter zu erklären. Diese Linie
liefert das fehlende Fundament: Was tut ein solcher Löser eigentlich, Schritt für Schritt?
Gradientenabstieg ist der einfachste Anfang – kein Newton, keine Nebenbedingungen, nur der
Gradient und eine Schrittweite.

## Vorab-Hypothesen (vor der Messung notiert, hier geprüft)

| Hypothese | Ergebnis |
|---|---|
| Exakte Liniensuche auf einer Quadratik reproduziert die geschlossene Schrittweiten-Formel | ✅ das Minimum einer Gittersuche (20.000 Schrittweiten zwischen 0 und 2·η aus der Formel) liegt beim Formelwert (gemessene Abweichung 0,0). Der Formelwert ist selbst ein Gitterpunkt: geprüft ist die Formel damit nur auf die Gitterweite, relativ $10^{-4}$ |
| Gemessene Konvergenzrate bleibt unter der theoretischen Schranke $\left(\frac{\kappa-1}{\kappa+1}\right)^2$ | ✅ bei allen vier geprüften Konditionszahlen |
| Feste Schrittweite oberhalb $2/\lambda_{\max}$ divergiert, unterhalb konvergiert sie | ✅ beim 0,99-fachen noch Annäherung, beim 1,01-fachen Divergenz (nicht genauer eingeklammert) |
| Backtracking (Armijo) braucht weniger Iterationen als die "sichere" feste Schrittweite $1/\lambda_{\max}$ | ✅ bei jeder geprüften Konditionszahl, mit wachsendem Vorsprung |
| Gradienten-Check gegen finite Differenzen unter $10^{-6}$ | ✅ Quadratik $1{,}93\cdot10^{-10}$, Rosenbrock $1{,}06\cdot10^{-10}$ |

## Befunde (gemessen, keine Behauptungen)

**Konvergenzrate: gemessen vs. theoretische Schranke** (exakte Liniensuche, $d=10$, 500 Schritte
Budget):

| Konditionszahl κ | Gemessene Rate/Schritt | Theoretische Schranke $\left(\frac{\kappa-1}{\kappa+1}\right)^2$ | Iterationen bis Konvergenz |
|---|---|---|---|
| 2 | 0,0830 | 0,1111 | 20 |
| 10 | 0,5700 | 0,6694 | 101 |
| 50 | 0,8287 | 0,9231 | 500 (Budget erreicht) |
| 200 | 0,8881 | 0,9802 | 500 (Budget erreicht) |

**Divergenzschwelle bei fester Schrittweite** ($d=6$, $\kappa=20$, Schwelle $2/\lambda_{\max}=0{,}1000$):

| Faktor × Schwelle | η | Divergiert? | f(x) nach 200 Schritten |
|---|---|---|---|
| 0,50 | 0,0500 | Nein | $2{,}12\cdot10^{-12}$ |
| 0,90 | 0,0900 | Nein | $7{,}13\cdot10^{-20}$ |
| 0,99 | 0,0990 | Nein | $2{,}56\cdot10^{-3}$ |
| 1,01 | 0,1010 | **Ja** | $2{,}28\cdot10^{4}$ |
| 1,10 | 0,1100 | **Ja** | $3{,}90\cdot10^{32}$ |
| 1,50 | 0,1500 | **Ja** | $2{,}14\cdot10^{121}$ |

**Backtracking vs. feste Schrittweite** ($d=10$, Budget 2000 Iterationen, feste Schrittweite
$=1/\lambda_{\max}$):

| κ | Iterationen (fest) | Iterationen (Backtracking) | f am Ende (fest) | f am Ende (Backtracking) |
|---|---|---|---|---|
| 5 | 89 | 43 | $4{,}73\cdot10^{-21}$ | $1{,}87\cdot10^{-21}$ |
| 20 | 386 | 131 | $4{,}88\cdot10^{-21}$ | $3{,}15\cdot10^{-21}$ |
| 100 | 1.969 | 887 | $4{,}98\cdot10^{-21}$ | $3{,}22\cdot10^{-21}$ |
| 500 | 2.000 (Budget) | 467 | $3{,}61\cdot10^{-7}$ | $3{,}17\cdot10^{-21}$ |
| 2.000 | 2.000 (Budget) | 1.896 | $1{,}03\cdot10^{-2}$ | $4{,}62\cdot10^{-21}$ |

Ab $\kappa=500$ erreicht die feste Schrittweite ihr Budget, **ohne wirklich konvergiert zu sein**
– Backtracking dagegen erreicht bei jeder dieser Konditionszahlen die Abbruchschwelle (Gradientennorm unter $10^{-10}$, $f$ dann in der Größenordnung $10^{-21}$). Die Schrittzahl bei $\kappa=500$ hängt empfindlich an der Rundung: Bei 24 Störungen des Startpunkts um relativ $10^{-14}$ lag sie zwischen 380 und 510 (bei $\kappa=5$, 20, 100 und 2.000 blieb sie gleich).

**Rosenbrock-Funktion** (Start $(-1{,}2,\ 1{,}0)$, Optimum $(1,1)$):

| Modus | Iterationen | Konvergiert? | f am Ende |
|---|---|---|---|
| Feste Schrittweite η=0,001 (Budget 5.000) | 5.000 (Budget) | Nein | $3{,}76\cdot10^{-3}$ |
| Backtracking (Armijo) | 767 | Ja | $1{,}19\cdot10^{-20}$ |

## Modell und Verfahren

- `gd_functions.py` – Testfunktionen: Quadratik $f(x)=\tfrac12 x^\top Ax$ mit kontrollierter
  Konditionszahl (Eigenwerte log-verteilt, zufällig rotiert) und Rosenbrock-Funktion; je
  Funktionswert, Gradient und Hesse-Matrix analytisch hergeleitet.
- `gd_optimizer.py` – `gradient_descent()` mit drei Schrittweiten-Modi: fest, exakte Liniensuche
  (geschlossene Formel), Backtracking/Armijo (Startschrittweite 1, Halbierung, Armijo-Konstante α = 0,3).
- `gd_evaluation.py` – Konditionszahl-Sweep, Divergenzschwelle, Backtracking-vs-fest-Vergleich,
  Korrektheits-Kette (exakte Liniensuche-Formel), Gradienten-Check.
- `gd_visualization.py` – Plotly: 2D-Kontur+Trajektorie, Konvergenzkurve, Konditionszahl-vs-Rate,
  Divergenz-Balken, Backtracking-vs-fest-Vergleich.

## Was die App zeigt

Funktion (Quadratik/Rosenbrock), Schrittweiten-Modus, Konditionszahl, feste Schrittweite, max.
Iterationen und Seed in der Sidebar; ein 2D-Kontur-Plot mit dem tatsächlichen Abstiegspfad und die
Konvergenzkurve für die aktuelle Konfiguration; der Konditionszahl-vs-Konvergenzrate-Sweep als
zentraler Befund; ein "📐"-Abschnitt mit der Korrektheits-Kette (exakte Liniensuche-Formel,
Divergenzschwelle, Backtracking-Vergleich, Gradienten-Check).

## Was nicht funktioniert hat / Grenzen

Bei dieser Vormessung bestätigte sich jede Vorab-Hypothese – keine Plan-Korrektur nötig. **Echte
Grenzen:** Nur unrestringierte Minimierung (Nebenbedingungen kommen erst in der Demo zu Lagrange/KKT). Die
interaktive App hält die Quadratik bei Dimension 2 (damit die Kontur sichtbar bleibt); die
Konditionszahl- und Backtracking-Sweeps laufen intern bei $d=10$, um zu zeigen, dass der Effekt
nicht nur ein 2D-Artefakt ist. Kein Vergleich zu Newton/Quasi-Newton (kommt in den nächsten
Demos) – diese Demo zeigt Gradientenabstieg für sich, nicht im Wettbewerb.

## Tests

41 Tests, `python -m pytest tests/ -v` (alle Sweeps sind reine, schnelle lineare Algebra ohne
Trainings-Chaotik):
- `test_functions.py` – Testfunktionen, Konditionszahl-Konstruktion, Gradienten gegen finite
  Differenzen.
- `test_optimizer.py` – alle drei Schrittweiten-Modi, Divergenz/Konvergenz.
- `test_evaluation.py` – Sweep-Funktionen mit billigen Parametern.
- `test_claims.py` – die Aussagen oben als Ungleichungen und Qualitäten geprüft (Rate unter der
  Schranke, Divergenz über der Schwelle, Backtracking nie langsamer, Budget bei κ=2000), mit
  Toleranzband (Modul-Fixtures für die teureren Sweeps), dazu die Schrittzahlen der Backtracking-Tabelle
  (±2 %, bei κ=500 als Band). Die übrigen Tabellenzahlen stammen aus den Auswertungsfunktionen in
  `gd_evaluation.py`, werden aber nicht einzeln geprüft.
- `test_presets.py`, `test_app.py` – Presets, Regler-Extremwerte, Funktionswechsel, Footer.
- `test_oracle_gradient_descent.py` – unabhängige Orakel: Eigenzerlegung (Pfad und Schrittzahl bei fester
  Schrittweite), `scipy.optimize` (Liniensuche, Rosenbrock-Gradient/Hesse-Matrix, BFGS-Minimum),
  Kantorowitsch-Schranke je Schritt.

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Streamlit-Oberfläche |
| `gd_constants.py` | Regler-Grenzen, Presets |
| `gd_functions.py` | Testfunktionen (Quadratik, Rosenbrock) |
| `gd_optimizer.py` | Gradientenabstieg, drei Schrittweiten-Modi |
| `gd_evaluation.py` | Sweeps, Korrektheits-Kette, Gradienten-Check |
| `gd_visualization.py` | Plotly-Plots |
| `gd_presets.py` | Permalink-Sync, Presets |
| `tests/` | pytest-Suite |

## Bewusst nicht umgesetzt

Kein Solver-Vergleich in der App – die Konvergenz wird gegen das **bekannte exakte
Optimum** geprüft ($x^*=0$ bzw. $(1,1)$). Die Tests vergleichen zusätzlich Liniensuche, Rosenbrock-Ableitungen
und Minimum mit SciPy.
Keine höherdimensionale interaktive Kontur (bleibt bei $d=2$ für die Visualisierung) – die
höherdimensionalen Sweeps zeigen den allgemeinen Fall separat.

## Lokal ausführen

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements-dev.txt
streamlit run app.py
```

## Literatur

- Cauchy, A.-L. (1847). *Méthode générale pour la résolution des systèmes d'équations
  simultanées.* Comptes Rendus de l'Académie des Sciences, 25, 536–538.
  (Zuschreibung nach C. Lemaréchal, *Cauchy and the Gradient Method*, Documenta Mathematica, Extra Volume ISMP,
  2012, 251–254.)
- R. M. Freund (2004). *The Steepest Descent Algorithm for Unconstrained Optimization*, MIT OpenCourseWare 15.084J,
  Abschnitt 3 (Konvergenzrate auf Quadratiken, Kantorowitsch-Ungleichung).
- S. Boyd & L. Vandenberghe (2004). *Convex Optimization*, Abschnitte 9.2 und 9.3 (Backtracking, Algorithmus 9.2).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Nichtlineare Optimierung: acht Stücke, zwei Äste](https://sebastianhanisch.net/konzepte-nichtlineare-optimierung.html).
