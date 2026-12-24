# Kurzanleitung

Die Oberfläche ist englisch, deshalb stehen die Namen der Schaltflächen hier kursiv auf Englisch.

**Beta-Version:** Fehler sind möglich, Meldungen sind willkommen (*Help* > *Report a problem*). Nichtlineare Effekte in der
Faser (Kerr, Raman, Brillouin) sind bisher nicht enthalten. Enthalten sind Dämpfung und Gruppendispersion, beide
linear, und die Sättigung des BOA. Ab 10 mW Spitzenleistung in einer Faser von mindestens 1 km erscheint unter der
Zeichnung eine Warnung zum Kerr-Effekt.

## Bedienung

- **Vorlage wählen** oder Bauteile links anklicken. Verbinden: von Anschluss zu Anschluss ziehen. Das rote
  Kreuz am gewählten Bauteil, Rechtsklick oder Entf löscht, R tauscht die Seiten, das Mausrad zoomt, Strg+Z geht zurück.
  Ziehen am Hintergrund verschiebt die Ansicht, Ziehen mit Umschalt markiert mehrere Bauteile.
- **BOA und Spiegel** haben ihre eigenen Fasern: Länge und Fasertyp stehen bei den Werten des Bauteils.
  Die Werte der Fasertypen sind typische Literaturwerte, *Own values* erlaubt eigene.
- **Function generator**: liegt als Bauteil auf der Arbeitsfläche und treibt jeden BOA. Klick darauf öffnet
  seine Werte: Pulsform (auch ein gemessener Puls), Pulslänge, Flanken, BOA-Strom, Frequenz. Der Strom kommt genau
  so am BOA an. *Follows the
  resonance* berechnet die Frequenz aus dem Aufbau. Eine getippte Frequenz verlässt die Resonanz, der
  Abstand in ns pro Umlauf steht darunter.
- **Play** lässt die Pulse laufen. In einer Faser läuft Licht über der Linie von Anschluss a nach b,
  darunter zurück. In langen Fasern sind die Pulse Punkte; *Selected part* zeigt sie vergrößert.
- **Follow wavelength**: im Menü eine oder mehrere Wellenlängen ankreuzen und *Play* drücken. Ein Punkt läuft
  ihren Weg durch den ganzen Aufbau. Am Punkt steht die Zeit seit dem Treiberpuls (halbe Höhe der steigenden
  Flanke), oben Ort, Spitzenleistung und Pulslänge. *Way* wählt den Umlauf mit dem kleinsten Verlust oder den
  Weg zu einer Fotodiode oder einem OSA. *Mark* setzt den Punkt und die Zeit an den Anfang, in die Mitte oder ans
  Ende des Pulses (halbe Spitzenleistung). Das breite Band ist die echte Pulslänge.
- **Reflections and branches**: kleine Punkte zeigen das Licht, das an Kopplern, Gittern und reflektierenden
  Bauteilen abzweigt, bis seine Spitzenleistung unter die gewählte Grenze fällt (anfangs 10 nW). Die Zahl ist
  der Verlust seit dem letzten BOA.
- **Return loss** bei Steckern, Kopplern, Isolatoren, Zirkulatoren und Filtern: Rückreflexion am Eingang,
  0 = keine. Typische Werte: PC-Stecker 45 dB, APC 60 dB, Koppler 55 dB, offenes flaches Faserende 14,7 dB.
- **Resonance of** beim Funktionsgenerator stellt die Frequenz auf die Resonanz eines Gitters.
- **Farben**: Der BOA ist grün, solange Strom fließt, sonst orange. Ein Kabel hat die Farbe der
  Wellenlänge mit dem meisten Licht, grau heißt ASE.
- **Bekannte Geräte** stehen unter *Devices and my parts*, sortiert nach Bauteil oder Hersteller. Oder das
  Bauteil anklicken und unter *Model* wählen (auch per Rechtsklick, *Model*). Name und Werte werden gesetzt, die
  Länge einer Faser bleibt, danach ist alles änderbar. Darunter stehen Herkunft und Einschränkungen der Werte.
- **OSA im Aufbau**: Rechtsklick wählt zwischen dem Licht dieses Moments und dem Mittelwert über viele Pulse, wie ihn
  ein echter OSA misst. Der höchste Pegel steht unter dem Bauteil.
- **Along the fiber**: OSA-Spektrum, Fotodiode und Pulsabstände an jeder Stelle einer Faser.
- **Größe ändern**: an der Ecke rechts unten am gewählten Bauteil ziehen, zum Beispiel um eine lange
  Spule in die Breite zu ziehen. Nur das Bild ändert sich, Länge und Ergebnis bleiben gleich, die Pulse
  stehen weiter an der richtigen Stelle. Rechtsklick, *Usual size* stellt die normale Größe her.
- **FBG array**: jedes Gitter steht in der Spur seiner Wellenlänge. Dort kehrt der Anteil um, der
  reflektiert wird. *Go to: At FBG array* springt zu dem Moment, *Selected part* vergrößert ihn.
- **Tempo**: 1/50× bis 50× oder *Pulse by pulse*. *Play* läuft von Puls zu Puls, der letzte wird wiederholt. *Reset* geht zu
  Puls 1 zurück, der nur aus ASE besteht.
- **Einschwingen**: *Until steady* rechnet so viele Umläufe wie nötig (höchstens 500) und spielt sie Puls
  für Puls ab, bis sich nichts mehr ändert. Der Puls steht oben und auf der Seite *Build-up*. Eingependelt
  heißt: Alle Linien bleiben innerhalb von 2 % der stärksten, das übrige Licht innerhalb von 2 %.
- **Koppler**: Bei 90/10 geht Licht aus Port 1 zu 90 % nach 3 und zu 10 % nach 4, aus Port 2 umgekehrt.
- **Mehrere Pulse**: Seite *Photodiode*, *Show* = 1 bis 10, 20 oder 40 Pulse hintereinander. Mit *Cut out
  the gaps* ohne die dunkle Zeit dazwischen, ohne Haken im wahren Zeitmaßstab.
- **Leistung**: Maus auf einen Anschluss halten zeigt Spitzen- und mittlere Leistung pro Wellenlänge,
  auf einem Bauteil den Verlust darin. Alles ist simuliert, nicht gemessen.
- **Faser aus Teilstücken**: Tabelle bei der Spule (*Add reel*), oder mehrere verbundene Fasern
  markieren und mit Rechtsklick *Join to one line*. Fehlende Konnektoren kommen mit 0,3 dB dazu
  (Annahme). *Split into single reels* macht es rückgängig.
- **Simulate measurement**: schneller Frequenzscan ohne Lesezeit des OSA. Die Maus über der Leistungskurve zeigt
  Spektrum und Fotodiodenpuls bei dieser Frequenz, ein Klick hält sie fest.
- **Reflexion testen**: Auf der Seite *Simulate measurement* unter *Test a reflection at* ein Bauteil wählen, zum
  Beispiel den Konnektor zwischen Spiegel und BOA, und die Reflexion in Prozent eintippen (oder Rechtsklick auf den
  Konnektor, *Test its reflection in a scan*). Der Scan läuft einmal ohne und einmal mit Reflexion. Gestrichelt = ohne,
  gepunktete Linien = Resonanzen über die Reflexion. Daneben steht, wo dadurch eine andere Linie gewinnt. Der Aufbau
  selbst bleibt unverändert; dauerhaft stellt man die Reflexion mit *Return loss* am Bauteil ein.
- **Temperatur**: *Room temperature* beim Funktionsgenerator für alles, *Warmer by* bei jeder Faser und
  jedem Gitter einzeln. Typische Werte: 7 ppm/K Laufzeit, etwa 10 pm/K beim Gitter.
- **Pulse power**: Spitzenleistung, Dauer (FWHM), Energie und mittlere Leistung des ganzen Pulses an jeder Verbindung,
  für beide Richtungen. Die drei Hauptwerte stehen auch an der Fotodiode und am BOA, die Spitzenleistung am
  verfolgten Punkt.
- **Lupe** (*Magnifier*): Maus kurz auf Fotodiode, OSA, Oszilloskop, Faser oder Gitter halten zeigt das Bauteil groß mit
  Achsen, auch während *Play* läuft. Das Häkchen schaltet sie ab.
- **Wellenlängen**: Sie kommen aus den Bauteilen (Gitter, Array, Filter, Laserquelle). Dort sind beliebige Werte
  von 1200 bis 1700 nm möglich, mehrere mit Komma getrennt. Das übrige Licht ist das ASE des BOA.
- **Bandpassfilter**: *Shape* wählt eine Gaußkurve oder ein flaches Band mit steilen Kanten, wie bei
  abstimmbaren Filtern mit einstellbarer Breite.
- **Help** rechts unten: *Guide* öffnet die Einführung noch einmal.
- **Reaktion des BOA**: BOA anklicken, Seite *Selected part*.
- **Eigene Bauteile**: *Save as own part ...* unter den Werten eines Bauteils. Sie stehen danach unter
  *Devices and my parts* und liegen in `my_parts.json` (nicht auf GitHub), Löschen mit Rechtsklick.
- **Eigene Vorlagen**: *Save as ...* speichert in den Ordner `my_setups`. Alle Dateien darin stehen oben
  in der Vorlagenliste. Der Ordner steht in `.gitignore` und bleibt auf diesem Rechner.
- **Konnektor einfügen**: Rechtsklick auf eine Verbindung, *Insert a connector* (0,3 dB, änderbar).
- **Oszilloskop im Aufbau**: Alle Fotodioden und der Funktionsgenerator sind mit Koaxkabeln angeschlossen
  (0,66 c, etwa 5 ns pro Meter). Die Länge steht bei der Fotodiode (*Coaxial cable*) und beim Generator
  (*Cable to the scope*, anfangs 1 m). Das Signal läuft sichtbar durch das Kabel, Klick öffnet die Seite
  *Oscilloscope*. Die Fotodiode selbst zeigt den Puls, sobald das Licht ankommt.
- **Fokus**: oben rechts unter *Focus* oder per Rechtsklick auf ein Bauteil wählen. *Play* läuft dann schnell durch
  den Rest der Periode. Am Bauteil läuft das Licht langsam (*Slow here*, mit dem Tempo neben *Play*) oder hält beim
  stärksten Licht an (*Pause here*, *Play* geht weiter). Mit *Until steady* zusammen sieht man dort jeden Puls bis zum
  eingeschwungenen Zustand.
- **Alle Kabel gleich lang**: Rechtsklick auf das Oszilloskop, *All cables 1 m* oder *All cables ...*.
- **Kanäle**: Auf der Seite *Oscilloscope* schalten Häkchen die Kanäle an und aus, auch per Rechtsklick auf das
  Oszilloskop. *OSA beside it* zeigt daneben das Spektrum eines OSA. *Draw live* zeichnet die Signale
  erst, wenn sie bei *Play* am Oszilloskop ankommen.
- **Zeitfenster**: *Time window* ankreuzen, unter *from* den Beginn wählen (Treiberpuls, Licht kommt zum BOA zurück,
  ein Bauteil oder dieser Moment) und die Länge eintippen. *Back* und *Forth* spielen es in Zeitlupe rückwärts und
  vorwärts, der Schieber stellt jeden Moment ein. Das Tempo neben *Play* gilt auch hier.
- **Reflect mode**: zeigt alle Pulse, die gleichzeitig unterwegs sind (bei Harmonischen mehrere), mit allen Reflexen.
  Ein oranger Ring heißt: Hier laufen Reflex und stärkerer Puls am gleichen Ort in die gleiche Richtung. Die
  Leistungen addieren sich, Interferenz rechnet das Modell nicht. Die Seite *Reflections* listet alle Reflexe mit
  ihrem Abstand zum nächsten Hauptpuls, Doppelklick zeigt den Moment. Stecker reflektieren nur mit *Return loss*.
- **At the pulse**: Zeit oder zurückgelegte Strecke am verfolgten Puls. Darüber steht auch die Spitzenleistung des
  ganzen Pulses mit allen Wellenlängen und ASE.
- **Pulsmitten in der Faser**: Faser anklicken. *Selected part* markiert die Mitte jedes Pulses und zeigt den Abstand
  in ns und m, *Along the fiber* dasselbe für jede Stelle.
- **Photodiode in Farben**: *Layers* füllt das Signal nach Wellenlängen, wahlweise nur die lasenden. Als lasend zählt,
  was mindestens zehnmal so viel Energie hat wie beim ersten Treiberpuls (reines ASE).
- **Schnappschüsse am OSA**: *Snapshot of the average* speichert die Kurve. In der Liste daneben ein- und ausblenden,
  umbenennen (Doppelklick) oder löschen.
- **Tempo je Faser**: Rechtsklick auf eine Faser, *Playback speed here*. Das Tempo gilt zusätzlich zum
  allgemeinen, solange das Licht in dieser Faser ist, und steht neben ihrem Namen. Eine mit *Join to one
  line* verbundene Strecke hat ein gemeinsames Tempo, einzelne Fasern jede ihr eigenes. Ist Licht in mehreren
  Fasern mit eigenem Tempo, zählt das langsamste.
- **Oscilloscope** zeigt den Treiberpuls und alle Fotodioden auf einer gemeinsamen Zeitachse, jede zu der
  Zeit, zu der das Signal ankommt (mit Faser, Koaxkabel und Bandbreite). Zeit pro Kästchen 1 ns bis 1 ms,
  Mausrad zoomt, Ziehen oder ◀ ▶ verschiebt, *Go to* springt zum Puls eines Kanals. *Align the pulses*
  legt die Pulse übereinander, *Cursors* misst Zeitabstände.
- **Photodiode** und **OSA** zeigen, was gerade ankommt, und daneben den Aufbau über viele Pulse bzw.
  das gemittelte Spektrum, wie ein echter OSA es misst.
- **Fiber spool**: Länge direkt eintippen oder die Rollen einzeln. *Take the line from an OTDR file ...* übernimmt Länge, Dämpfung und Spleißverluste aus einer OTDR-Messung
  (`.sor` oder Text mit den Spalten Entfernung und Pegel). *Fiber loss* zeigt Messung und Rechnung.
- **Round trips** listet alle geschlossenen Wege mit Umlaufzeit, Resonanzfrequenz und Verlust.
- *Save as ...* und *Open ...* speichern und laden Aufbauten.

## Eigene Startwerte

`local_setup.json` im Programmordner enthält die eigenen Wellenlängen und die Knöpfe für die lange Faser.
Ohne diese Datei startet das Programm mit allgemeinen Werten. Sie steht in `.gitignore` und kommt so
nicht in ein Repository. Aufbau der Datei: siehe `pulssim/local.py`.

Formeln und Grenzen des Modells: [calculations.md](calculations.md).
