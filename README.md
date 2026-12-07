# Kamerstemmen

Herken Tweede Kamerleden en bewindspersonen aan hun stem, in podcasts, radio en tv.

Deze repo bevat **geen stemafdrukken**, alleen het recept. Het recept is een lijst met fragmenten uit het openbare
debatgeluid van de Tweede Kamer ([`fragmenten.tsv`](fragmenten.tsv)) en een script dat daar zelf de afdrukken van
maakt ([`kamerstemmen.py`](kamerstemmen.py)).

## Gebruik

Nodig: [uv](https://docs.astral.sh/uv/) en [ffmpeg](https://ffmpeg.org/).

```bash
uv run kamerstemmen.py maak
```

Hiermee haal je per persoon de fragmenten op bij de Kamer en maak je de afdrukken. Ze komen in `kamerstemmen.npz`.
Voor iedereen duurt dat ruim een uur. Wil je er maar een paar, geef dan `--naam "Rob Jetten"` mee (dat mag vaker).

```bash
uv run kamerstemmen.py vergelijk opname.mp3 --van 63 --tot 95
```

Hiermee hoor je wie er spreekt tussen seconde 63 en 95. Neem een stuk waarin één persoon praat, liefst 10 seconden
of meer. Je krijgt de beste kandidaten en hun score:

```
0.96  Dilan Yeşilgöz-Zegerius
0.16  Rob Jetten
0.11  Alexander Kops

Herkend: Dilan Yeşilgöz-Zegerius
```

Wil je een hele aflevering doen, splits het geluid dan eerst per spreker. Dat heet diarisatie, bijvoorbeeld met
pyannote. Vergelijk daarna elke stem.

In je eigen code: `kamerstemmen.npz` bevat `names` en `vectors` (eenheidslengte, float32). De score is het
inproduct met de embedding van je fragment.

## Hoe het werkt

- **Model:** [CAM++](https://github.com/modelscope/3D-Speaker) (3D-Speaker, VoxCeleb), via
  [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Klein (30 MB) en snel, op een gewone CPU. In een vergelijking op
  Nieuwsuur-afleveringen liet het van vier modellen het grootste gat zien tussen dezelfde stem en andere stemmen.
  Wespeaker ResNet34, TitaNet-large en ERes2NetV2 deden het slechter.
- **Fragmenten:** per persoon drie lange beurten uit verschillende debatten. Dat zijn verschillende dagen, zalen en
  microfoons, zodat de afdruk de stem vastlegt en niet de zaal. Wie wanneer sprak, komt van
  [gehoord.de/beraadslagingen](https://gehoord.de/beraadslagingen). Die site legt de sprekers van Debat Direct op de
  ondertitels.
- **Geluid:** de Kamer bewaart het geluid van elk debat als HLS. Je vraagt het op per tijdvak:
  `https://livestreaming.<…>.tweedekamer.nl/<live|datum>/<zaal>/audio/prog_index.m3u8?start=<UTC>&end=<UTC>`.
  Het tijdvak begint op een segmentgrens van 3,84 s. Daarom slaat het script de eerste 6 seconden over, ook omdat de
  voorzitter daar vaak nog praat. Het neemt maximaal 40 s per fragment.
- **Controle:** de fragmenten van één persoon moeten op elkaar lijken (gemiddeld ≥ 0,6). Een fragment waarin toch
  iemand anders praat, valt zo af. Bij negen mensen lukte dat niet, en die staan niet in de lijst.
- **Herkennen:** cosinusgelijkenis tegen het gemiddelde van de fragmenten. Iemand telt als herkend vanaf **0,80**, met
  minstens **0,1** voorsprong op de volgende kandidaat. Dezelfde stem scoort in de praktijk 0,83–1,0, andere stemmen
  meestal onder 0,70. Tussen 0,75 en 0,80 zaten in podcasts de fouten, vooral bij gemengde stemmen, zoals een
  presentator met ingevoegde fragmenten.

## Wie erin staan

164 Kamerleden en bewindspersonen (zoals Kamer en kabinet waren in december 2026), elk met twee of drie fragmenten uit
april tot en met december 2026. Ontbreekt er iemand of klopt een fragment niet? Maak een issue aan.

## Privacy

Een stemafdruk met een naam erbij is een biometrisch gegeven: een bijzondere categorie persoonsgegevens onder de AVG
(artikel 9), ook als het om een publiek figuur gaat. Daarom staan de afdrukken hier niet. Wie ze maakt, verwerkt ze
zelf en is er zelf verantwoordelijk voor.

- Gebruik ze voor een doel waarvoor dat mag, zoals journalistiek of onderzoek naar het publieke debat.
- Publiceer de afdrukken niet.
- Herken er geen mensen mee buiten hun publieke rol.

## Licentie

De code valt onder MIT (zie [LICENSE](LICENSE)). De fragmentenlijst is CC0. Het geluid zelf is van de Tweede Kamer.
