# Linearna regresija pomoću jednostavne neuronske mreže u Deep Netts biblioteci

## 1. Opis problema

Cilj ovog projekta je implementacija primera linearne regresije pomoću jednostavne neuronske mreže korišćenjem Java biblioteke **Deep Netts**.

Polazni primer je zasnovan na vežbi u kojoj se u biblioteci PyTorch prikazuje kako jednostavna neuronska mreža može da nauči linearnu funkciju oblika:

y = wx + b


U ovom projektu isti problem je implementiran u Java okruženju pomoću Deep Netts biblioteke. Model dobija jednu ulaznu vrednost `x` i pokušava da predvidi izlaznu vrednost `y`.

Osnovna funkcija za generisanje podataka je:

y = 2x + 1 + noise


Cilj modela je da nauči približnu linearnu zavisnost između promenljivih `x` i `y`, uprkos prisustvu šuma u podacima.


## 2. Podaci

Podaci korišćeni u projektu su sintetički generisani u Java programu. Nije korišćen spoljašnji skup podataka.

Generisano je 100 instanci. Vrednosti ulazne promenljive `x` kreću se od `0` do `9.9` sa korakom `0.1`.

Struktura osnovnog skupa podataka je:

| Kolona | Opis |
|---|---:|
| `x` | Ulazna numerička vrednost |
| `y` | Izlazna vrednost generisana funkcijom `y = 2x + 1 + noise` |

Osnovni skup podataka čuva se u fajlu:


output/data.csv


Pored osnovnog skupa podataka, u projektu su generisani i dodatni podaci za eksperimente:

- podaci sa promenjenim parametrima linearne funkcije `k` i `n`,
- podaci sa povećanim nivoom šuma,
- podaci sa dodatim outlierima,
- trening i test skup za proveru generalizacije modela.

Pošto su podaci sintetički, numerički i jednostavne strukture, nije bilo potrebno kompleksno preprocesiranje. Podaci su direktno učitavani iz CSV fajlova u Deep Netts `DataSet` strukturu.

---

## 3. Arhitektura modela

Korišćena je najjednostavnija neuronska mreža za problem linearne regresije.

Arhitektura modela:


1 ulazni neuron -> 1 izlazni neuron


Model prima jednu vrednost `x` i vraća jednu predikciju `y_pred`.

U Deep Netts biblioteci model je implementiran kao `FeedForwardNetwork` sa:

- jednim ulaznim slojem,
- jednim izlaznim slojem,
- linearnom aktivacionom funkcijom,
- MSE funkcijom greške.

Pošto je problem regresioni, koristi se linearna aktivaciona funkcija na izlazu.

Primer konfiguracije modela:

java
FeedForwardNetwork neuralNet = FeedForwardNetwork.builder()
        .addInputLayer(1)
        .addOutputLayer(1, ActivationType.LINEAR)
        .lossFunction(LossType.MEAN_SQUARED_ERROR)
        .randomSeed(42)
        .build();


---

## 4. Trening

Za trening modela korišćen je `BackpropagationTrainer` sa SGD optimizacionim algoritmom.

Osnovna podešavanja treninga:

| Parametar | Vrednost |
|---|---:|
| Broj epoha | 1000 |
| Learning rate | 0.01 |
| Funkcija greške | Mean Squared Error |
| Optimizator | SGD |
| Seed | 42 |

Tokom treninga model minimizuje razliku između stvarnih vrednosti `y` i predikcija `y_pred`.

Nakon treninga model je korišćen za predikciju nove vrednosti:


x = 12


Za idealnu funkciju bez šuma:


y = 2x + 1


očekivana vrednost za `x = 12` je:


y = 25


Dobijena predikcija osnovnog modela bila je:


y_pred = 24.00696


Predikcija je bliska očekivanoj vrednosti, što pokazuje da je model naučio približnu linearnu zavisnost.

---

## 5. Analiza osetljivosti i hiperparametarska optimizacija

U okviru projekta sprovedeno je više eksperimenata kako bi se analiziralo ponašanje modela pri promeni broja epoha, learning rate-a, parametara funkcije, nivoa šuma i prisustva outliera.

### 5.1. Uticaj broja epoha

Testirane su sledeće vrednosti broja epoha:


1, 5, 10, 50, 100, 300, 500, 1000


Rezultati su sačuvani u fajlu:


output/epoch_experiment.csv


Dobijeni rezultati:

| Broj epoha | MSE | R² | Predikcija za x = 12 |
|---:|---:|---:|---:|
| 1 | 1.1779 | 0.9656 | 24.1952 |
| 5 | 0.9590 | 0.9720 | 24.1117 |
| 10 | 0.8721 | 0.9745 | 24.0573 |
| 50 | 0.8309 | 0.9757 | 24.0071 |
| 100 | 0.8308 | 0.9757 | 24.0070 |
| 300 | 0.8308 | 0.9757 | 24.0070 |
| 500 | 0.8308 | 0.9757 | 24.0070 |
| 1000 | 0.8308 | 0.9757 | 24.0070 |

Na osnovu rezultata vidi se da se greška smanjuje sa povećanjem broja epoha do približno 50 epoha. Nakon toga rezultati ostaju skoro isti, što znači da model dolazi do stabilnog rešenja i dodatne epohe ne donose značajno poboljšanje.

### 5.2. Uticaj learning rate-a

Testirane su sledeće vrednosti learning rate-a:


0.0001, 0.001, 0.01, 0.05, 0.1


Rezultati su sačuvani u fajlu:


output/learning_rate_experiment.csv


Dobijeni rezultati:

| Learning rate | MSE | R² | Predikcija za x = 12 |
|---:|---:|---:|---:|
| 0.0001 | 0.6659 | 0.9806 | 25.1113 |
| 0.001 | 0.6662 | 0.9805 | 25.1490 |
| 0.01 | 0.8308 | 0.9757 | 24.0070 |
| 0.05 | NaN | NaN | NaN |
| 0.1 | NaN | NaN | NaN |

Rezultati pokazuju da su vrednosti `0.0001` i `0.001` dale najbolje i najstabilnije rezultate. Kod većih vrednosti learning rate-a, `0.05` i `0.1`, dolazi do numeričke nestabilnosti, što se vidi kroz `NaN` vrednosti.

To pokazuje da prevelik learning rate može da destabilizuje trening, dok manje vrednosti omogućavaju stabilnije učenje.

### 5.3. Promena funkcije i nivoa šuma

U ovom eksperimentu menjani su parametri linearne funkcije:


y = kx + n + noise


Testirane su različite vrednosti za `k`, `n` i `noise`.

Rezultati su sačuvani u fajlu:


output/custom_function_experiment.csv


Dobijeni rezultati:

| k | n | Noise | MSE | R² | Predikcija za x = 12 |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 1.0 | 0.8 | 0.6662 | 0.9805 | 25.1490 |
| 3.0 | 5.0 | 0.8 | 0.6662 | 0.9912 | 41.1490 |
| -1.5 | 2.0 | 0.8 | 0.6662 | 0.9654 | -15.8510 |
| 2.0 | 1.0 | 1.5 | 2.3420 | 0.9352 | 25.2793 |
| 2.0 | 1.0 | 2.5 | 6.5055 | 0.8397 | 25.4656 |

Za funkciju `y = 3x + 5`, očekivana vrednost za `x = 12` je `41`, a model je predvideo `41.1490`. Za funkciju `y = -1.5x + 2`, očekivana vrednost za `x = 12` je `-16`, a model je predvideo `-15.8510`.

Rezultati pokazuju da model uspešno uči različite linearne funkcije. Povećanjem nivoa šuma sa `0.8` na `1.5` i `2.5`, MSE raste, dok R² opada. To znači da veći šum otežava modelu da precizno nauči linearnu zavisnost.

### 5.4. Dodavanje outliera

U posebnom eksperimentu dodati su outlieri u skup podataka. Outlieri predstavljaju vrednosti koje značajno odstupaju od očekivane linearne zavisnosti.

Rezultati su sačuvani u fajlu:


output/outlier_experiment.csv


Dobijeni rezultati:

| Dataset | MSE | R² | Predikcija za x = 12 |
|---|---:|---:|---:|
| Normalni podaci | 0.6662 | 0.9805 | 25.1490 |
| Podaci sa outlierima | 6.4480 | 0.8421 | 25.7139 |

Dodavanje outliera značajno povećava MSE i smanjuje R² vrednost. To pokazuje da ekstremne vrednosti negativno utiču na kvalitet regresionog modela, jer pomeraju naučenu regresionu pravu i otežavaju modelu da dobro opiše većinu podataka.

---

## 6. Rezultati evaluacije

Za osnovni model, treniran nad celim osnovnim skupom podataka sa 1000 epoha i learning rate-om `0.01`, dobijeni su sledeći rezultati:

| Metrika | Vrednost |
|---|---:|
| MSE | 0.8308 |
| R² | 0.9757 |
| Predikcija za x = 12 | 24.00696 |

Idealna vrednost funkcije `y = 2x + 1` za `x = 12` iznosi `25`. Dobijena predikcija je bliska očekivanoj vrednosti, što potvrđuje da model uspešno uči linearnu zavisnost.

### Train/test evaluacija

Skup podataka je podeljen na trening i test skup u odnosu 80:20. Model je treniran samo na trening skupu, dok je test skup korišćen za proveru generalizacije.

Rezultati su sačuvani u fajlu:


output/train_test_results.csv


Dobijeni rezultati:

| Dataset | MSE | R² |
|---|---:|---:|
| Train | 0.7020 | 0.9686 |
| Test | 0.5556 | 0.7819 |

Na trening skupu model postiže visok R² rezultat, što pokazuje da dobro opisuje podatke korišćene za treniranje. Na test skupu R² je niži, ali model i dalje prati linearnu zavisnost. Razlika može nastati zbog toga što je test skup manji i osetljiviji na šum.

Predikcije na test skupu sačuvane su u fajlu:


output/test_predictions.csv


Ovaj fajl sadrži kolone:

| Kolona | Opis |
|---|---|
| `x` | Ulazna vrednost iz test skupa |
| `y_true` | Stvarna vrednost |
| `y_pred` | Predikcija modela |

Na osnovu ovog fajla moguće je nacrtati grafik i uporediti stvarne i predviđene vrednosti na test skupu.

---

## 7. Diskusija

Rezultati pokazuju da jednostavna neuronska mreža sa jednim ulazom i jednim izlazom može uspešno da nauči linearnu zavisnost.

Eksperiment sa brojem epoha pokazuje da model brzo dolazi do stabilnog rešenja. Nakon oko 50 epoha, MSE i R² se skoro ne menjaju, što znači da dodatne epohe ne donose značajno poboljšanje.

Analiza learning rate-a pokazuje da ovaj hiperparametar ima veliki uticaj na stabilnost treninga. Vrednosti `0.0001` i `0.001` dale su najbolje rezultate, dok su vrednosti `0.05` i `0.1` dovele do `NaN` rezultata, što ukazuje na numeričku nestabilnost.

Eksperiment sa različitim funkcijama pokazuje da model može da nauči različite linearne zavisnosti, uključujući pozitivne i negativne nagibe. Sa druge strane, povećanje šuma dovodi do povećanja MSE greške i smanjenja R² vrednosti.

Dodavanje outliera značajno pogoršava kvalitet modela. MSE raste sa `0.6662` na `6.4480`, dok R² opada sa `0.9805` na `0.8421`. Ovo potvrđuje da su regresioni modeli osetljivi na ekstremne vrednosti u podacima.

Train/test evaluacija pokazuje da model ima dobre performanse na trening skupu i razumne performanse na test skupu. Niži R² na test skupu može biti posledica manjeg broja test primera i šuma u podacima.

---

## 8. Zaključak

U ovom projektu uspešno je implementiran primer linearne regresije pomoću jednostavne neuronske mreže u Deep Netts biblioteci.

Projekat prikazuje kompletan proces rada sa neuronskom mrežom:

1. generisanje sintetičkih podataka,
2. definisanje modela,
3. podešavanje funkcije greške i optimizacionog algoritma,
4. treniranje modela,
5. evaluaciju pomoću MSE i R² metrika,
6. analizu uticaja hiperparametara,
7. analizu uticaja šuma i outliera,
8. proveru generalizacije pomoću train/test podele.

Dobijeni rezultati potvrđuju da jednostavna neuronska mreža može uspešno da nauči linearnu funkciju. Takođe je pokazano da broj epoha, learning rate, nivo šuma i prisustvo outliera značajno utiču na kvalitet modela.

---

## Pokretanje projekta

Projekat je implementiran u Javi korišćenjem Maven-a.

Potrebno je imati instaliran:

- JDK,
- Maven,
- IDE po izboru, na primer IntelliJ IDEA.

Pokretanje iz terminala:

bash
mvn clean compile
mvn exec:java


Alternativno, projekat se može pokrenuti direktno iz IntelliJ IDEA okruženja pokretanjem glavne klase:


LinearRegressionDeepNetts


Nakon pokretanja, program generiše CSV fajlove u folderu:


output/


Glavni izlazni fajlovi su:


output/data.csv
output/predictions.csv
output/epoch_experiment.csv
output/learning_rate_experiment.csv
output/custom_function_experiment.csv
output/outlier_experiment.csv
output/train_test_results.csv
output/test_predictions.csv


---
