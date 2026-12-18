# Versionsverlauf – MusicAI

Dieses Dokument erfasst Änderungen, die Verhalten, Daten oder Voraussetzungen des Projekts betreffen.

## 0.3.0 – 14. Dezember 2026

Überarbeitung der Erzeugung. Auslöser war eine Messung der bisherigen Ausgaben gegen die Quell-Songs (Da Tweekaz) mit dem projekteigenen Analysator: Tempo-Messwerte 102–116 statt 151 BPM (derselbe Detektor liest bei den Ran-D-Quellen 79–103, Tempo-Zahlen sind also nur Anhaltspunkte), Dynamikumfang 4–6 statt 14–16 dB, Energieverlauf über die Zeit praktisch flach (0,04–0,09 statt 0,41–0,55). Das passt zu „klingt wie übereinandergelegte Clips, kein Aufbau“.

- **Songaufbau:** Stücke werden abschnittsweise geplant (Intro, Build-up, Drop, Breakdown, Outro; kurze Stücke bekommen kürzere Pläne, 8-s-Vorschauen gleich den Drop). Jeder Abschnitt hat einen eigenen Prompt-Baustein und einen Pegelverlauf. Neues Modul `structure.py`, Schalter `generation.structure`, im Studio „Songaufbau“.
- **Takt-Raster:** Segmente beginnen und enden auf ganzen Takten, der Kontext einer Fortsetzung besteht aus ganzen Takten. Das Tempo kommt aus dem Feld „Tempo“, einer BPM-Angabe im Prompt oder dem Stilprofil.
- **Tempo-Korrektur:** Sobald 12 s Audio vorliegen (zweiter Versuch bei 24 s), wird bei bekanntem Zieltempo das bisher Erzeugte per Zeitdehnung (ffmpeg `atempo`, höchstens ±15 %) angeglichen, aber nur, wenn zwei Messungen (erste/zweite Hälfte) übereinstimmen. Spätere Segmente übernehmen das Tempo aus ihrem Kontext. Abschaltbar mit `generation.tempo_correction`.
- **Fortsetzungs-Kontext:** Der Kontext besteht aus ganzen Takten und ist ein Vielfaches des EnCodec-Rasters (640 Samples), damit die Naht bei jedem Tempo, auch 143/146/151 BPM, exakt sitzt.
- **Prompts:** Keine Verneinungen mehr („no distorted artifacts“, „no vocals“). Der Qualitätsanker ist positiv formuliert; ein gesetztes Zieltempo ersetzt die BPM-Angabe des Profils.
- **Mischungen:** Höchstens 3 Stile, mindestens 10 % Anteil. Acht Stile zu je 12,5 % hoben sich fast auf.
- **Mastering:** Einheitliche Lautheit nach den lauten Abschnitten und ein Begrenzer, der erst bei Spitzen über 0,85 weich eingreift; leise Abschnitte bleiben leise. Nach dem Rendern stehen im Job-Log zwei Messungen (Tempo, Dynamikumfang, Energieverlauf): die der Modell-Ausgabe vor Pegelverlauf/Mastering und die des fertigen Stücks. Nur die erste sagt etwas über das Modell.
- **Adapter prüfen:** Neuer Job (Button „Adapter prüfen“, `python start.py evaluate <creator>`, `POST /api/creators/<id>/evaluate`) misst den Loss auf Trainings-Clips mit Basismodell und mit dem Adapter in steigender Stärke (0,1 / 0,25 / 0,5 / 1,0) und sagt, ob das Training gelernt hat, in die falsche Richtung zielt oder übersteuert. Erste Messung (Da Tweekaz, nur Basismodell und volle Stärke): Basismodell 3,9–5,2, mit Adapter 7,3–7,5 pro Clip, also nahe am Zufall (7,62); der Adapter verschlechtert das Modell. Die bisherigen Adapter enden bei einem Loss von 7,0–7,8 (Zufall: 7,62); ob das Training oder die schwierige Musik (stark verzerrte Kicks) die Ursache ist, belegt erst diese Messung.
- Neu im Studio und in der CLI: Tempo (`--bpm`), Songaufbau (`--no-structure`) und Versionen (`--variants`, 1–4 Stücke desselben Auftrags mit aufeinanderfolgenden Seeds, wie bei Suno).
- Hinweis zur Geschwindigkeit: Auf der NAS-CPU braucht `musicgen-large` laut Job-Logs rund 4–17 Minuten pro Sekunde Audio (30 s: 1 h 53 min bis 5 h 44 min; 8 s: 2 h 17 min). Das Job-Log warnt jetzt, wenn keine GPU gefunden wird.
- Neue Tests: `tests/test_structure.py` (Planung, Takt-Raster, Pegelverlauf, Mastering, abschnittsweise Erzeugung mit Modell-Ersatz, Mix-Grenzen).

### ComfyUI entfernt (0.3.0)
- Render-Jobs warten nicht mehr auf ComfyUI; MusicAI braucht es nicht mehr. Die Einstellungen `generation.wait_for_comfy` und `generation.comfy_*` sind entfallen. Ein neben dem Rendern laufendes GPU-/RAM-Programm (etwa LTX-2) wird nicht mehr abgewartet.

### Training-Fehler gefunden (0.3.0)
- **Ursache der schlechten Adapter:** MusicGen-large hat `dropout=0.1`. Im Trainingsmodus lag der Loss des *unveränderten* Basismodells bei 8,79 (Zufall: 7,62), im Auswertungsmodus bei 4,23. Die Adapter lernten, dieses Rauschen auszugleichen, und verschlechterten das Modell (Stärke 0,1: 5,14; ab 0,25: ~7,3). Alle bisherigen Adapter sind dadurch unbrauchbar und müssen neu trainiert werden.
- **Behoben:** `train.disable_dropout` schaltet Dropout/Layerdrop des Basismodells beim Training ab; eine Warnung erscheint, wenn der erste Loss über 7 liegt. Der Adapter-Check misst zusätzlich das Basismodell im Trainingsmodus.
- **Alle Creator gleichzeitig:** Bei Stil-Stärke 0 (nur Profile, keine Adapter) gilt die Begrenzung auf 3 Stile nicht mehr.

## 0.2.20 – 14. Dezember 2026

- Ein unterbrochenes Training (Neustart, Abbruch, Absturz) setzt nach der zuletzt gespeicherten Epoche fort statt bei Epoche 0. Der Checkpoint enthält nun Epoche und Datenschlüssel; fortgesetzt wird nur, wenn Trainingsdaten, Basismodell, LoRA-Rang und Epochenzahl exakt übereinstimmen. Die Adam-Momente starten neu, der Lernraten-Verlauf wird fortgesetzt.
- Die ETA-Anzeige im Training rechnet bei einer Fortsetzung nur mit den tatsächlich in diesem Lauf berechneten Schritten.
- Jobs-Ansicht: „Beendete löschen“ zeigt die Anzahl (z. B. „(3)“), ist ohne beendete Jobs deaktiviert und meldet das Ergebnis („3 beendete Jobs gelöscht.“). Die Rückfrage entfällt: ein Klick löscht sofort; laufende und wartende Jobs sind nie betroffen.
- Alle Buttons der WebUI lösen sofort aus, ohne Bestätigungsdialog (Neustart, Training starten, Creator entfernen, Stück löschen, alle Stücke löschen). „Creator entfernen“ lässt den trainierten Adapter immer erhalten; nur die Rechte-Grundlage wird weiter abgefragt, weil sie eine Pflichteingabe ist.
- Neue Tests (`tests/test_resume.py`, ein Fortsetzungstest in `tests/test_ml.py`).

## 0.2.19 – 14. Dezember 2026

- Render-Jobs ohne gewählten Stil (Basismodell-Vergleich) brechen nicht mehr mit „Mindestens ein Stil braucht ein Gewicht > 0“ ab, sondern erzeugen mit dem Basismodell und der Beschreibung.
- `generation.comfy_path` ist projektrelativ (`../ComfyUI`). Der Windows-Laufwerkspfad wurde unter Linux auf der NAS falsch an das Projektverzeichnis angehängt und löste eine irreführende „Ordner fehlt“-Warnung aus.

- Sicherheit: Die NAS-Begrenzung für Creator-Ordner ließ sich mit `..` im Pfad umgehen und war unter Linux/Synology faktisch das ganze Dateisystem (`/`). Pfade werden nun normalisiert geprüft; ohne `paths.nas_root` gilt unter Linux nur die Freigabe `/volumeN/<share>` (sonst der Projektordner).
- Die API lehnt zu große (> 1 MB), ungültige oder nicht-objektförmige JSON-Anfragen mit 400/413 ab statt mit einem 500-Fehler.
- Der Setup-Download von ffmpeg wird gegen die veröffentlichte SHA-256-Summe geprüft und bei Abweichung verworfen (wie schon beim portablen Python).
- Ein Stück lässt sich nicht mehr löschen, solange ein Render-Job dafür wartet oder läuft.

## 0.2.18 – 6. Dezember 2026

- Die Audio-Tokenanzahl berücksichtigt das MusicGen-Codebook-Delay. Kurze Rundungsreste lösen dadurch keine zusätzliche Fortsetzung mit einem abrupten Endübergang aus.
- Die feste Mindestanzahl von 64 Tokens entfällt, damit kurze Restpassagen passend zur angeforderten Länge berechnet werden.

## 0.2.17 – 28. November 2026

- Audiofortsetzungen überblenden nun das zeitlich passende Ende des rekonstruierten Kontexts. Die bisherige Verbindung konnte frühere Passagen wiederholen und den Rhythmus verschieben.
- Segmentlänge und Kontext werden geprüft. Ungültige Samples und Fortsetzungen ohne neue Samples brechen mit einer konkreten Fehlermeldung ab.
- Das Studio bietet direkte Einzel-Creator-Auswahl, Basismodell-Auswahl und normierte Mischanteile. Große Creator-Mischungen zeigen einen Hinweis für Stilvergleiche.
- Neue Render-Aufträge speichern auch bei zufälliger Wahl einen konkreten Seed für spätere Vergleichsläufe.

## 0.2.16 – 12. November 2026

- MusicGen wechselt bei fehlendem CUDA-Gerät auch bei expliziter GPU-Konfiguration auf CPU und lädt dabei unquantisiert. Render-Jobs zeigen das gewählte Gerät im Job-Log.
- Die ComfyUI-Bereitschaftsprüfung wartet unbegrenzt. Einzelne HTTP-Abfragen dürfen standardmäßig bis zu 60 Sekunden auf eine Antwort warten und werden anschließend wiederholt.

## 0.2.15 – 28. Oktober 2026

- Der Queue-Button heißt nun „Als Nächstes“. Ein bereits laufender Job bleibt zwingend Nr. 1; der vorgezogene wartende Job wird daher direkt dahinter als Nr. 2 ausgeführt.

## 0.2.14 – 28. Oktober 2026

- Die Queue-Umsortierung nutzt nun die NAS-sichere MusicAI-Datenbank-API statt einer nur in ASMRAI vorhandenen Massenoperation. ↑/↓ und „An Position 1“ sind damit ausführbar.

## 0.2.13 – 28. Oktober 2026

- Die Jobliste wird als echte Queue dargestellt: laufende Arbeit zuerst, anschließend wartende Jobs in ihrer gespeicherten Reihenfolge. Sie zeigt nun `Nr. 1`, `Nr. 2` usw. statt die umgekehrte Datenbank-ID-Reihenfolge.
- ↑, ↓ und „An Position 1“ ordnen die gesamte wartende Queue dauerhaft um. Die API und die Übersichtsseite verwenden dieselbe Reihenfolge.

## 0.2.12 – 26. Oktober 2026

- Die Job-Warteschlange verwendet jetzt wie ASMRAI priorisierte, FIFO-stabile Einträge mit Schutz gegen veraltete Queue-Einträge nach einer Umordnung. Wartende Jobs können serverseitig vorgezogen oder innerhalb ihrer Job-Art umsortiert werden.
- Abbruchanforderungen werden sofort im sichtbaren Job-Log protokolliert; ein Neustart reiht angefangene Jobs vor späteren Wartenden wieder ein.

## 0.2.11 – 26. Oktober 2026

- Die wartende MusicAI-Erzeugung prüft die vorhandene lokale ComfyUI-Installation auf Port `8189` statt auf dem falschen Port `8188`.
- Beim Neustart werden laufende oder wartende Jobs wieder eingereiht, statt als unterbrochen stehenzubleiben. Der bestehende Render-Job setzt damit die Prüfung gegen den korrekten Dienst fort.

## 0.2.10 – 26. Oktober 2026

- Die zentrale Pfadbereinigung erkennt das letzte echte MusicAI-Projektverzeichnis in Proxy-URLs. Dadurch werden Windows-, UNC- und Access-Proxy-Aliasse desselben Creator-Ordners samt Titeln zuverlässig vereinheitlicht und zusammengeführt.

## 0.2.9 – 26. Oktober 2026

- Creator-Ordner werden bei Dashboard-Hinzufügen, Inbox-Scan und Startbereinigung alias-unabhängig verglichen. Derselbe NAS-Ordner kann nicht mehr über einen Windows-, UNC- oder Proxy-Pfad doppelt registriert werden.

## 0.2.8 – 26. Oktober 2026

- Stiltraining verwendet standardmäßig nur die dominante Tempo-Familie eines Creators. Abweichende Nebenstile verwässern den LoRA-Adapter nicht mehr; die Einstellung `training.dominant_tempo_only` kann bei Bedarf deaktiviert werden.

## 0.2.7 – 26. Oktober 2026

- Halbtempo-/Doppeltempo-Erkennungen werden zur dominanten Tempo-Familie eines Creators zusammengeführt. Profil, Prompt und künftige Trainings-Captions verwenden damit bei Ran-D das dominante Hardstyle-Tempo statt eines verfälschten Durchschnitts.

## 0.2.6 – 25. Oktober 2026

- Render-Jobs warten jetzt abbrechbar auf den lokalen ComfyUI-Statusdienst, bevor MusicGen geladen oder Audio erzeugt wird. Der Jobstatus zeigt die Wartephase und versucht die Verbindung in konfigurierbaren Intervallen erneut.

## 0.2.5 – 24. Oktober 2026

- MusicAI verwendet nur noch seine eigene `.venv`, das eigene portable Python unter `runtime/python` und das eigene FFmpeg unter `runtime/ffmpeg`.
- Der Windows-Starter hat keinen Fallback auf gemeinsame Laufzeitordner mehr.
- Die optionale Dashboard-Host-Registrierung enthält keine Queue-, Whisper- oder Logger-Abhängigkeiten zu anderen Projekten.
- Fehleranalyse und Dokumentation verweisen auf eigenständig konfigurierbare lokale Dienste statt auf ein Nachbarprojekt.
- Die Erzeugung verwendet Qualitätsanker auch bei leerer Beschreibung; die Adapter-Stärke ist zum Schutz vor Artefakten auf 1,25 begrenzt. Das Dashboard empfiehlt 30-Sekunden-Vorschauen und eine Stil-Stärke von 0,6–1,1.

## 0.2.4 – 19. Oktober 2026

- Ausschließlich lokale NAS-Pfade: UNC-/Proxy-Pfade werden auf den vorhandenen gemappten NAS-Laufwerksbuchstaben (hier `B:\`) umgestellt. SQLite verwendet damit keinen UNC-Zugriff mehr.
- Alte Proxy-/Containerpfade werden beim Start auf den lokalen NAS-Projektpfad umgestellt; doppelte Creator-Verknüpfungen desselben Ordners werden in der Datenbank sicher zusammengeführt.
- Der Starter verhindert parallele MusicAI-Instanzen mit einer NAS-kompatiblen Sperre.
- SQLite hält pro MusicAI-Prozess eine serialisierte Verbindung statt bei jeder Abfrage neue SMB-Dateisperren zu erzeugen.

## 0.2.1 – 18. Oktober 2026

- Creator-Ordner werden im Dashboard über einen NAS-Ordnerbrowser ausgewählt; das manuelle Pfadfeld wurde entfernt.
- Der Server beschränkt die Ordnernavigation und jede verknüpfte Quelle auf die NAS-Freigabe des Projekts. Lokale Laufwerke außerhalb der Freigabe werden abgewiesen.
- SQLite-Zugriffe auf der NAS-Freigabe wiederholen vorübergehende SMB-I/O- und Sperrfehler; ein zweiter Serverstart startet keinen zusätzlichen Watcher mehr.
- Der Starter hält für den Dashboard-Betrieb eine NAS-kompatible Ein-Instanz-Sperre und verweigert parallele Starts eindeutig.

## 0.2.0 – 17. Oktober 2026

- Training prüft die Modell- und Quantisierungsvoraussetzungen vor dem zeitintensiven Sammeln von Audioausschnitten.
- Fehlendes `bitsandbytes` wird mit einer präzisen, direkt ausführbaren Lösung gemeldet.
- Neues strukturiertes Fehlerdiagnose-Protokoll: `logs/diagnostics.log` enthält Start-, Job- und Fehlerereignisse als JSON-Zeilen.
- Fehleranalyse erkennt Probleme mit `bitsandbytes` und `decoder_start_token_id` gezielt.
- `python start.py version` zeigt Version und Pfad zu diesem Verlauf; `doctor` enthält die Version.

## 0.1.0 – 12. Oktober 2026

- Erste lokale MusicGen-/LoRA-Pipeline mit Analyse, Stilprofilen, Rechte-Sperre, WebUI und Hintergrundjobs.
