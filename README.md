# Mediastemmen

Herken Kamerleden, bewindspersonen, presentatoren, journalisten en andere publieke stemmen aan hun stem, in
podcasts, radio en tv.

Deze repo bevat **geen stemafdrukken**, alleen het recept:

- [`fragmenten.tsv`](fragmenten.tsv): fragmenten uit het openbare debatgeluid van de Tweede Kamer;
- [`media.tsv`](media.tsv): beurten uit podcasts en uitzendingen, met de tijden waarop die persoon praat;
- [`mediastemmen.py`](mediastemmen.py): een script dat daar zelf de afdrukken van maakt.

## Gebruik

Nodig: [uv](https://docs.astral.sh/uv/) en [ffmpeg](https://ffmpeg.org/).

```bash
uv run mediastemmen.py maak
```

Hiermee haal je het geluid op bij de Kamer en de podcasts en maak je de afdrukken. Ze komen in `mediastemmen.npz`.
Voor iedereen duurt dat een paar uur. Wil je er maar een paar, geef dan `--naam "Rob Jetten"` mee (dat mag vaker).
Met `--bron kamer` of `--bron media` neem je maar één van de twee lijsten.

```bash
uv run mediastemmen.py vergelijk opname.mp3 --van 63 --tot 95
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

In je eigen code: `mediastemmen.npz` bevat `names` en `vectors` (eenheidslengte, float32). De score is het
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
- **Podcasts en uitzendingen:** de stemmen in [gehoord.de/media](https://gehoord.de/media) zijn per aflevering
  gescheiden (diarisatie) en daarna van een naam voorzien, deels door een taalmodel. Dat taalmodel zit er vaak naast,
  maar zelden twee keer op dezelfde manier. Daarom telt een naam alleen als de stem eronder in verschillende
  afleveringen hetzelfde klinkt: een aflevering blijft staan als die gemiddeld minstens 0,80 lijkt op de andere die
  blijven staan, en er moeten er minstens twee overblijven. Bij Kamerleden moet de stem ook passen bij hun afdruk uit
  de Kamer (≥ 0,75). Twee namen met dezelfde stem (bijvoorbeeld een presentator die soms onder de naam van zijn
  vaste gast staat) zijn met de hand uitgezocht. Per aflevering staan de beurten erbij (`spans`, in seconden): tot
  twaalf van de langste, elk hooguit 30 s.
- **Controle:** de fragmenten van één persoon moeten op elkaar lijken (gemiddeld ≥ 0,6). Een fragment waarin toch
  iemand anders praat, valt zo af. Bij negen mensen lukte dat niet, en die staan niet in de lijst.
- **Herkennen:** cosinusgelijkenis tegen het gemiddelde van de fragmenten. Iemand telt als herkend vanaf **0,80**, met
  minstens **0,1** voorsprong op de volgende kandidaat. Dezelfde stem scoort in de praktijk 0,83–1,0, andere stemmen
  meestal onder 0,70. Tussen 0,75 en 0,80 zaten in podcasts de fouten, vooral bij gemengde stemmen, zoals een
  presentator met ingevoegde fragmenten.

## Wie erin staan

- **Kamer:** 164 Kamerleden en bewindspersonen (zoals Kamer en kabinet waren in december 2026), elk met twee of drie
  fragmenten uit april tot en met december 2026.
- **Media:** 60 mensen met een publieke rol, elk uit twee tot vier afleveringen van 27 podcasts en programma's
  (eind oktober tot en met december 2026): presentatoren, journalisten, columnisten, vaste gasten en (oud-)politici.
  Gewone gasten (getuigen, familieleden, mensen die één keer iets vertellen) staan er bewust niet in.

Het geluid van podcasts staat bij de uitgever. Die kan een aflevering weghalen of er andere reclame in zetten, en dan
kloppen de tijden niet meer. Het script ziet dat aan de lengte en slaat die aflevering dan over. Het geluid van
Nieuwsuur staat zelf al in stukjes op `nu.jeroenwollaars.nl/stemmen/` en blijft daar staan.

Ontbreekt er iemand of klopt een fragment niet? Maak een issue aan.

## Privacy

Een stemafdruk met een naam erbij is een biometrisch gegeven: een bijzondere categorie persoonsgegevens onder de AVG
(artikel 9), ook als het om een publiek figuur gaat. Daarom staan de afdrukken hier niet. Wie ze maakt, verwerkt ze
zelf en is er zelf verantwoordelijk voor.

- Gebruik ze voor een doel waarvoor dat mag, zoals journalistiek of onderzoek naar het publieke debat.
- Publiceer de afdrukken niet.
- Herken er geen mensen mee buiten hun publieke rol.

## Licentie

De code valt onder MIT (zie [LICENSE](LICENSE)). De fragmentenlijsten zijn CC0. Het geluid zelf is van de Tweede
Kamer en van de uitgevers van de podcasts en programma's.
