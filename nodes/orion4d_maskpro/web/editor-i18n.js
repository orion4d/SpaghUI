// The original markup contains both English and French. Keep both as lookup
// keys, and bind only static UI nodes before the document and file lists load.
(() => {
  const languages=['en','fr','de','es','it'];
  const catalog=`Language|Langue|Sprache|Idioma|Lingua
Zoom|Zoom|Zoom|Zoom|Zoom
Progressive zoom|Zoom progressif|Stufenloser Zoom|Zoom progresivo|Zoom progressivo
Zoom percentage|Zoom en pourcentage|Zoom in Prozent|Porcentaje de zoom|Zoom in percentuale
Toggle mask view (M)|Basculer l’affichage du masque (M)|Maskenansicht umschalten (M)|Alternar vista de máscara (M)|Cambia vista maschera (M)
Mask Only|Masque seul|Nur Maske|Solo máscara|Solo maschera
Clear the entire mask (C)|Effacer tout le masque (C)|Gesamte Maske löschen (C)|Borrar toda la máscara (C)|Cancella tutta la maschera (C)
Clear Mask|Effacer le masque|Maske löschen|Borrar máscara|Cancella maschera
Deselect everything (Ctrl+D / Esc)|Tout désélectionner (Ctrl+D / Échap)|Auswahl aufheben (Strg+D / Esc)|Deseleccionar todo (Ctrl+D / Esc)|Deseleziona tutto (Ctrl+D / Esc)
Clear Selection|Désélectionner|Auswahl aufheben|Deseleccionar|Deseleziona
Fill the current selection (A)|Remplir la sélection active (A)|Aktuelle Auswahl füllen (A)|Rellenar la selección actual (A)|Riempi selezione corrente (A)
Fill Selection|Remplir la sélection|Auswahl füllen|Rellenar selección|Riempi selezione
Invert the mask (I)|Inverser le masque (I)|Maske umkehren (I)|Invertir máscara (I)|Inverti maschera (I)
Invert|Inverser|Umkehren|Invertir|Inverti
Export|Exporter|Exportieren|Exportar|Esporta
Save & Close|Enregistrer et fermer|Speichern und schließen|Guardar y cerrar|Salva e chiudi
Active tool shortcuts|Raccourcis de l’outil actif|Tastenkürzel des aktiven Werkzeugs|Atajos de la herramienta activa|Scorciatoie dello strumento attivo
Tools|Outils|Werkzeuge|Herramientas|Strumenti
Global tools (T)|Outils globaux (T)|Globale Werkzeuge (T)|Herramientas globales (T)|Strumenti globali (T)
Pen (P)|Plume vectorielle (P)|Zeichenstift (P)|Pluma (P)|Penna (P)
Path selection (V)|Sélection de tracés (V)|Pfadauswahl (V)|Selección de trazados (V)|Selezione tracciati (V)
Shape Builder (F)|Shape Builder (F)|Formerstellung (F)|Creador de formas (F)|Crea forme (F)
Transform pixel mask (R)|Transformer le masque pixels (R)|Pixelmaske transformieren (R)|Transformar máscara de píxeles (R)|Trasforma maschera pixel (R)
Hand (H) · Hold Space to pan|Main (H) · Espace temporaire|Hand (H) · Leertaste zum Verschieben halten|Mano (H) · Mantén Espacio para desplazar|Mano (H) · Tieni premuto Spazio per spostare la vista
Brush (B) · Eraser (X)|Pinceau (B) · Gomme (X)|Pinsel (B) · Radierer (X)|Pincel (B) · Borrador (X)|Pennello (B) · Gomma (X)
Freehand lasso (L) / polygonal (K)|Lasso libre (L) / polygonal (K)|Lasso (L) / Polygon-Lasso (K)|Lazo libre (L) / poligonal (K)|Lazo libero (L) / poligonale (K)
Ellipse (E)|Ellipse (E)|Ellipse (E)|Elipse (E)|Ellisse (E)
Rectangle (S)|Rectangle (S)|Rechteck (S)|Rectángulo (S)|Rettangolo (S)
Gradient (G)|Dégradé (G)|Verlauf (G)|Degradado (G)|Sfumatura (G)
Magic wand (W)|Baguette magique (W)|Zauberstab (W)|Varita mágica (W)|Bacchetta magica (W)
NAVIGATOR|NAVIGATEUR|NAVIGATOR|NAVEGADOR|NAVIGATORE
Click or drag to pan|Cliquer ou glisser pour déplacer la vue|Zum Verschieben klicken oder ziehen|Haz clic o arrastra para desplazar la vista|Fai clic o trascina per spostare la vista
Fit|Ajuster|Einpassen|Ajustar|Adatta
Zoom out|Dézoomer|Verkleinern|Alejar|Riduci
Zoom in|Zoomer|Vergrößern|Acercar|Ingrandisci
DISPLAY|AFFICHAGE|ANSICHT|VISTA|VISTA
Mask color|Couleur du masque|Maskenfarbe|Color de máscara|Colore maschera
Mask|Masque|Maske|Máscara|Maschera
Pixel grid from 800%|Grille de pixels dès 800 %|Pixelraster ab 800 %|Cuadrícula a partir del 800 %|Griglia pixel dall’800 %
Layers|Calques|Ebenen|Capas|Livelli
LAYERS|CALQUES|EBENEN|CAPAS|LIVELLI
+ Pixels|+ Pixels|+ Pixel|+ Píxeles|+ Pixel
+ Path|+ Tracé|+ Pfad|+ Trazado|+ Tracciato
Layer stack|Pile de calques|Ebenenstapel|Pila de capas|Pila livelli
Move up|Monter|Nach oben|Subir|Sposta su
Move down|Descendre|Nach unten|Bajar|Sposta giù
Duplicate|Dupliquer|Duplizieren|Duplicar|Duplica
Delete|Supprimer|Löschen|Eliminar|Elimina
Opacity|Opacité|Deckkraft|Opacidad|Opacità
VECTOR PEN|PLUME VECTORIELLE|ZEICHENSTIFT|PLUMA VECTORIAL|PENNA VETTORIALE
Pen|Plume|Zeichenstift|Pluma|Penna
Points|Points|Punkte|Puntos|Punti
Path|Tracé|Pfad|Trazado|Tracciato
+ Point|+ Point|+ Punkt|+ Punto|+ Punto
− Point|− Point|− Punkt|− Punto|− Punto
Convert|Convertir|Umwandeln|Convertir|Converti
Segment|Segment|Segment|Segmento|Segmento
ACTIVE TOOL|OUTIL ACTIF|AKTIVES WERKZEUG|HERRAMIENTA ACTIVA|STRUMENTO ATTIVO
Remove legacy fills from this layer|Retirer les anciens remplissages de ce calque|Alte Füllungen dieser Ebene entfernen|Quitar rellenos antiguos de esta capa|Rimuovi i vecchi riempimenti dal livello
New path|Nouveau tracé|Neuer Pfad|Nuevo trazado|Nuovo tracciato
Close|Fermer|Schließen|Cerrar|Chiudi
Finish|Terminer|Beenden|Finalizar|Termina
Delete path|Supprimer le tracé|Pfad löschen|Eliminar trazado|Elimina tracciato
Click for a corner, drag for handles. Click the first point to close. Ctrl selects points, Alt converts, Ctrl+Alt selects segments. Enter or Esc finishes. Shift snaps handles to 45°.|Plume : clic pour un angle, glisser pour les poignées, premier point pour fermer. Ctrl : sélection directe · Alt : convertir · Ctrl + Alt : segment (temporaires). Entrée / Échap : terminer. Maj : poignées par pas de 45°.|Klick für Ecken, ziehen für Griffe. Ersten Punkt zum Schließen anklicken. Strg wählt Punkte, Alt wandelt um, Strg+Alt wählt Segmente. Eingabe oder Esc beendet den Pfad. Umschalt rastet bei 45° ein.|Haz clic para crear una esquina y arrastra para ajustar los controles. Cierra en el primer punto. Ctrl selecciona puntos, Alt convierte y Ctrl+Alt selecciona segmentos. Intro o Esc termina. Mayús ajusta a 45°.|Fai clic per un angolo e trascina per le maniglie. Chiudi sul primo punto. Ctrl seleziona punti, Alt converte e Ctrl+Alt seleziona segmenti. Invio o Esc termina. Maiusc vincola a 45°.
Close the path, then use Shape Builder (F) to create a pixel mask.|Fermez le tracé, puis utilisez Shape Builder (F) pour créer un masque pixels.|Schließe den Pfad und erstelle mit der Formerstellung (F) eine Pixelmaske.|Cierra el trazado y usa el Creador de formas (F) para crear una máscara de píxeles.|Chiudi il tracciato e usa Crea forme (F) per creare una maschera pixel.
Shape Builder|Shape Builder|Formerstellung|Creador de formas|Crea forme
Source|Source|Quelle|Origen|Origine
Closed shapes|Formes fermées|Geschlossene Formen|Formas cerradas|Forme chiuse
Enclosed regions|Régions délimitées|Umschlossene Bereiche|Regiones delimitadas|Aree delimitate
Mode|Mode|Modus|Modo|Modalità
+ Add|+ Ajouter|+ Hinzufügen|+ Añadir|+ Aggiungi
− Subtract|− Retirer|− Abziehen|− Restar|− Sottrai
Gray level|Niveau de gris|Grauwert|Nivel de gris|Livello di grigio
Create mask|Créer le masque|Maske erstellen|Crear máscara|Crea maschera
Clear selection|Effacer la sélection|Auswahl löschen|Borrar selección|Cancella selezione
Click or drag to select regions. Alt removes a region. Enter creates a pixel layer and keeps the paths.|Cliquez ou glissez sur les régions. Alt retire une région. Entrée crée un calque pixels et conserve les tracés.|Klicken oder ziehen zum Auswählen. Alt entfernt einen Bereich. Eingabe erstellt eine Pixelebene und behält die Pfade.|Haz clic o arrastra para seleccionar regiones. Alt quita una región. Intro crea una capa de píxeles y conserva los trazados.|Fai clic o trascina per selezionare le aree. Alt rimuove un’area. Invio crea un livello pixel e mantiene i tracciati.
AI cutout settings|Réglages du détourage IA|KI-Freistellung einrichten|Ajustes de recorte con IA|Impostazioni scontorno IA
AI|IA|KI|IA|IA
AI CUTOUT|DÉTOURAGE IA|KI-FREISTELLUNG|RECORTE CON IA|SCONTORNO IA
AI engine|Moteur IA|KI-Modelltyp|Motor de IA|Motore IA
Browse…|Parcourir…|Durchsuchen…|Examinar…|Sfoglia…
Include|Inclure|Einschließen|Incluir|Includi
Exclude|Exclure|Ausschließen|Excluir|Escludi
Undo last|Annuler le dernier|Letzte zurück|Deshacer último|Annulla ultimo
Clear guides|Effacer les repères|Markierungen löschen|Borrar guías|Cancella guide
Auto preview|Aperçu automatique|Automatische Vorschau|Vista previa automática|Anteprima automatica
Updating preview…|Calcul de l’aperçu…|Vorschau wird aktualisiert…|Actualizando vista previa…|Aggiornamento anteprima…
Preview · {0} object(s). Apply to keep the mask.|Aperçu · {0} objet(s). Cliquez sur Appliquer pour conserver le masque.|Vorschau · {0} Objekt(e). Mit Anwenden die Maske übernehmen.|Vista previa · {0} objeto(s). Pulsa Aplicar para conservar la máscara.|Anteprima · {0} oggetto/i. Premi Applica per conservare la maschera.
Refine selection|Affiner la sélection|Auswahl verfeinern|Afinar selección|Affina selezione
Drag a point or box to move it. Drag a handle to resize. Shift-drag to draw a new box.|Glissez un point ou un rectangle pour le déplacer, une poignée pour le redimensionner. Maj + glisser pour tracer un nouveau rectangle.|Punkt oder Rahmen ziehen zum Verschieben, Griff zum Skalieren. Umschalt + Ziehen für einen neuen Rahmen.|Arrastra un punto o rectángulo para moverlo y un tirador para ajustar el tamaño. Mayús + arrastrar para crear otro rectángulo.|Trascina un punto o un rettangolo per spostarlo, una maniglia per ridimensionarlo. Maiusc + trascina per un nuovo rettangolo.
Right-click a point or outline to delete it. Inside a box, right-click to exclude or, in Rectangle mode, delete the box.|Clic droit sur un point ou un contour pour le supprimer. À l’intérieur, le clic droit ajoute un point négatif ou, en mode Rectangle, supprime le rectangle.|Rechtsklick auf Punkt oder Rahmen zum Löschen. Im Inneren setzt ein Rechtsklick einen negativen Punkt oder löscht im Rechteckmodus das Rechteck.|Clic derecho en un punto o borde para eliminarlo. Dentro, añade un punto negativo o, en modo Rectángulo, elimina el rectángulo.|Clic destro su un punto o bordo per eliminarlo. All’interno aggiunge un punto negativo o, in modalità Rettangolo, elimina il rettangolo.
Choose a SAM 3.1 Multiplex .safetensors file.|Choisissez un fichier SAM 3.1 Multiplex .safetensors.|SAM 3.1 Multiplex .safetensors auswählen.|Elige un archivo SAM 3.1 Multiplex .safetensors.|Scegli un file SAM 3.1 Multiplex .safetensors.
Add a positive point or a rectangle.|Ajoutez un point positif ou un rectangle.|Positiven Punkt oder Rechteck hinzufügen.|Añade un punto positivo o un rectángulo.|Aggiungi un punto positivo o un rettangolo.
No match. Adjust the points or rectangles.|Aucun résultat. Ajustez les points ou les rectangles.|Kein Treffer. Punkte oder Rechtecke anpassen.|Sin resultados. Ajusta los puntos o rectángulos.|Nessun risultato. Regola i punti o i rettangoli.
Up to 128 points and 128 rectangles.|Maximum de 128 points et 128 rectangles.|Bis zu 128 Punkte und 128 Rechtecke.|Hasta 128 puntos y 128 rectángulos.|Fino a 128 punti e 128 rettangoli.
Refresh models|Actualiser les modèles|Modelle aktualisieren|Actualizar modelos|Aggiorna modelli
Prompt|Description|Beschreibung|Descripción|Descrizione
Use English. Separate objects with commas. Use − to exclude.|En anglais, séparez les objets par des virgules. Utilisez − pour exclure.|Englische Begriffe mit Kommas trennen. Mit − ausschließen.|En inglés, separa los objetos con comas. Usa − para excluir.|In inglese, separa gli oggetti con virgole. Usa − per escludere.
Confidence|Confiance|Konfidenz|Confianza|Confidenza
Order by|Trier par|Sortieren nach|Ordenar por|Ordina per
Largest first|Taille décroissante|Größte zuerst|Mayor primero|Più grandi prima
Left to right|De gauche à droite|Von links nach rechts|De izquierda a derecha|Da sinistra a destra
Object (0 = all)|Objet (0 = tous)|Objekt (0 = alle)|Objeto (0 = todos)|Oggetto (0 = tutti)
Grow / shrink (px)|Dilatation ± (px)|Erweitern ± (px)|Dilatar ± (px)|Espandi ± (px)
Feather (px)|Contour doux (px)|Weiche Kante (px)|Suavizado (px)|Sfumatura (px)
Device|Processeur|Gerät|Dispositivo|Dispositivo
Invert mask|Inverser le masque|Maske umkehren|Invertir máscara|Inverti maschera
Install SAM 3.1 Multiplex in Models → Segmentation.|Installez SAM 3.1 Multiplex dans Models → Segmentation.|SAM 3.1 Multiplex unter Models → Segmentation installieren.|Instala SAM 3.1 Multiplex en Models → Segmentation.|Installa SAM 3.1 Multiplex in Models → Segmentation.
Connect an image to use AI cutout.|Connectez une image pour le détourage IA.|Bild für KI-Freistellung verbinden.|Conecta una imagen para el recorte con IA.|Collega un’immagine per lo scontorno IA.
Enter a short English description.|Saisissez une courte description en anglais.|Kurze englische Beschreibung eingeben.|Escribe una descripción breve en inglés.|Inserisci una breve descrizione in inglese.
No match. Try a different prompt or lower the confidence.|Aucun résultat. Changez la description ou baissez le seuil de confiance.|Kein Treffer. Beschreibung ändern oder Konfidenz senken.|Sin resultados. Cambia la descripción o reduce la confianza.|Nessun risultato. Cambia descrizione o riduci la confidenza.
SAM 3.1 · Objects found · {0}|SAM 3.1 · Objets détectés · {0}|SAM 3.1 · Objekte gefunden · {0}|SAM 3.1 · Objetos detectados · {0}|SAM 3.1 · Oggetti trovati · {0}
SpaghUI is busy. Try again after the current run.|SpaghUI est occupé. Réessayez après le calcul en cours.|SpaghUI ist beschäftigt. Nach dem aktuellen Lauf erneut versuchen.|SpaghUI está ocupado. Espera al final de la ejecución.|SpaghUI è occupato. Riprova alla fine del calcolo.
Model list error|Erreur de chargement des modèles|Fehler beim Laden der Modelle|Error al cargar modelos|Errore nel caricamento dei modelli
Models folder|Dossier des modèles|Modellordner|Carpeta de modelos|Cartella modelli
Model|Modèle|Modell|Modelo|Modello
Loading…|Chargement…|Wird geladen…|Cargando…|Caricamento…
Keep the current mask|Conserver le masque actuel|Aktuelle Maske behalten|Conservar la máscara actual|Mantieni la maschera attuale
If enabled, the new AI mask is merged with the current one.|Fusionne le nouveau masque IA avec le masque actuel.|Führt die neue KI-Maske mit der aktuellen Maske zusammen.|Combina la nueva máscara de IA con la actual.|Unisce la nuova maschera IA a quella attuale.
Apply|Appliquer|Anwenden|Aplicar|Applica
GLOBAL TOOLS|OUTILS GLOBAUX|GLOBALE WERKZEUGE|HERRAMIENTAS GLOBALES|STRUMENTI GLOBALI
GLOBAL TOOLS & AI|OUTILS GLOBAUX ET IA|GLOBALE WERKZEUGE UND KI|HERRAMIENTAS GLOBALES E IA|STRUMENTI GLOBALI E IA
Blur Contour|Flou du contour|Kontur weichzeichnen|Desenfocar contorno|Sfoca contorno
Smooth Mask|Lisser le masque|Maske glätten|Suavizar máscara|Leviga maschera
Image Threshold|Seuil de l’image|Bildschwelle|Umbral de imagen|Soglia immagine
Mask Threshold|Seuil du masque|Maskenschwelle|Umbral de máscara|Soglia maschera
Dilate Radius|Rayon de dilatation|Erweiterungsradius|Radio de expansión|Raggio di espansione
Contract Radius|Rayon de contraction|Verkleinerungsradius|Radio de contracción|Raggio di contrazione
BRUSH|PINCEAU|PINSEL|PINCEL|PENNELLO
Size|Taille|Größe|Tamaño|Dimensione
Hardness|Dureté|Härte|Dureza|Durezza
Smoothing|Lissage|Glättung|Suavizado|Levigatura
Spacing|Espacement|Abstand|Espaciado|Spaziatura
Shape|Forme|Form|Forma|Forma
Round|Rond|Rund|Redondo|Rotondo
Square|Carré|Quadrat|Cuadrado|Quadrato
Custom|Personnalisé|Eigene Form|Personalizado|Personalizzato
In data/maskpro/brushes|Dans data/maskpro/brushes|In data/maskpro/brushes|En data/maskpro/brushes|In data/maskpro/brushes
Reload|Recharger|Neu laden|Recargar|Ricarica
or file name|ou nom du fichier|oder Dateiname|o nombre de archivo|o nome file
Load|Charger|Laden|Cargar|Carica
Rotation|Rotation|Drehung|Rotación|Rotazione
Open brush grid|Voir les pinceaux|Pinselübersicht öffnen|Ver pinceles|Mostra pennelli
LASSO|LASSO|LASSO|LAZO|LAZO
Feather|Contour progressif|Weiche Kante|Desvanecer|Sfuma bordo
Autofill|Remplissage auto|Automatisch füllen|Relleno automático|Riempimento automatico
Add|Ajouter|Hinzufügen|Añadir|Aggiungi
Click near the first point to close the polygon. Right-click also closes it. Esc cancels.|Cliquez près du premier point pour fermer le polygone. Le clic droit le ferme aussi. Échap annule.|Zum Schließen auf den ersten Punkt oder mit der rechten Maustaste klicken. Esc bricht ab.|Haz clic cerca del primer punto o usa el botón derecho para cerrar. Esc cancela.|Fai clic vicino al primo punto o usa il tasto destro per chiudere. Esc annulla.
ELLIPSE / CIRCLE|ELLIPSE / CERCLE|ELLIPSE / KREIS|ELIPSE / CÍRCULO|ELLISSE / CERCHIO
Center origin (Alt)|Depuis le centre (Alt)|Von der Mitte aus (Alt)|Desde el centro (Alt)|Dal centro (Alt)
Hold Ctrl for perfect circle|Maintenez Ctrl pour tracer un cercle|Strg für einen Kreis gedrückt halten|Mantén Ctrl para un círculo|Tieni premuto Ctrl per un cerchio
RECTANGLE / SQUARE|RECTANGLE / CARRÉ|RECHTECK / QUADRAT|RECTÁNGULO / CUADRADO|RETTANGOLO / QUADRATO
Corner radius|Rayon des angles|Eckenradius|Radio de esquina|Raggio angoli
Hold Ctrl for perfect square|Maintenez Ctrl pour tracer un carré|Strg für ein Quadrat gedrückt halten|Mantén Ctrl para un cuadrado|Tieni premuto Ctrl per un quadrato
GRADIENT|DÉGRADÉ|VERLAUF|DEGRADADO|SFUMATURA
Radial|Radial|Radial|Radial|Radiale
The gradient fades to transparent within the active selection.|Le dégradé va vers la transparence et respecte la sélection active.|Der Verlauf wird transparent und bleibt auf die aktive Auswahl beschränkt.|El degradado se desvanece dentro de la selección activa.|La sfumatura diventa trasparente entro la selezione attiva.
MAGIC WAND|BAGUETTE MAGIQUE|ZAUBERSTAB|VARITA MÁGICA|BACCHETTA MAGICA
Tolerance|Tolérance|Toleranz|Tolerancia|Tolleranza
Average|Moyenne|Mittelwert|Promedio|Media
Custom brushes|Pinceaux personnalisés|Eigene Pinsel|Pinceles personalizados|Pennelli personalizzati
Refresh|Actualiser|Aktualisieren|Actualizar|Aggiorna
Add to the current selection|Ajouter à la sélection actuelle|Zur aktuellen Auswahl hinzufügen|Añadir a la selección actual|Aggiungi alla selezione attuale
Eraser (X)|Gomme (X)|Radierer (X)|Borrador (X)|Gomma (X)
Brush (B)|Pinceau (B)|Pinsel (B)|Pincel (B)|Pennello (B)
Expand / collapse layers|Déplier / replier les calques|Ebenen ein- oder ausklappen|Expandir o contraer capas|Espandi o comprimi i livelli
Collapse|Replier|Einklappen|Contraer|Comprimi
Collapse settings|Replier les réglages|Einstellungen einklappen|Contraer ajustes|Comprimi impostazioni
HAND|MAIN|HAND|MANO|MANO
Drag to pan. Hold Space to use the Hand tool temporarily.|Glissez pour déplacer la vue. Espace active temporairement la main.|Zum Verschieben ziehen. Leertaste für die Hand gedrückt halten.|Arrastra para desplazar la vista. Mantén Espacio para usar la mano temporalmente.|Trascina per spostare la vista. Tieni premuto Spazio per usare la mano temporaneamente.
Fit to window|Ajuster à la fenêtre|An Fenster anpassen|Ajustar a ventana|Adatta alla finestra
Recenter|Recentrer|Zentrieren|Centrar|Ricentra
Tool|Outil|Werkzeug|Herramienta|Strumento
Freehand lasso|Lasso libre|Freihand-Lasso|Lazo libre|Lazo libero
Polygonal lasso|Lasso polygonal|Polygon-Lasso|Lazo poligonal|Lazo poligonale
Brush / Eraser|Pinceau / Gomme|Pinsel / Radierer|Pincel / Borrador|Pennello / Gomma
Hand|Main|Hand|Mano|Mano
Lasso|Lasso|Lasso|Lazo|Lazo
Ellipse|Ellipse|Ellipse|Elipse|Ellisse
Rectangle|Rectangle|Rechteck|Rectángulo|Rettangolo
Gradient|Dégradé|Verlauf|Degradado|Sfumatura
Magic wand|Baguette magique|Zauberstab|Varita mágica|Bacchetta magica
Settings|Réglages|Einstellungen|Ajustes|Impostazioni
Brush|Pinceau|Pinsel|Pincel|Pennello
Eraser|Gomme|Radierer|Borrador|Gomma
Transform|Transformer|Transformieren|Transformar|Trasforma
Drag|Glisser|Ziehen|Arrastrar|Trascina
Pan|Déplacer la vue|Ansicht verschieben|Desplazar vista|Sposta vista
Wheel|Molette|Mausrad|Rueda|Rotella
Direct|Direct|Direkt|Directa|Diretta
Enter|Entrée|Eingabe|Intro|Invio
Paths|Tracés|Pfade|Trazados|Tracciati
Shift|Maj|Umschalt|Mayús|Maiusc
Multi-select|Sélection multiple|Mehrfachauswahl|Selección múltiple|Selezione multipla
Del|Suppr|Entf|Supr|Canc
Remove|Retirer|Entfernen|Quitar|Rimuovi
Esc|Échap|Esc|Esc|Esc
Clear|Effacer|Löschen|Borrar|Cancella
Inside|Intérieur|Innen|Interior|Interno
Move|Déplacer|Verschieben|Mover|Sposta
Corners|Coins|Ecken|Esquinas|Angoli
Handle|Poignée|Griff|Control|Maniglia
Constrain|Contraindre|Einschränken|Restringir|Vincola
Confirm|Valider|Bestätigen|Confirmar|Conferma
Cancel gesture|Annuler le geste|Aktion abbrechen|Cancelar gesto|Annulla gesto
Polygonal|Polygonal|Polygonal|Poligonal|Poligonale
Freehand|Libre|Freihand|Libre|Libero
Click|Clic|Klick|Clic|Clic
First point to close|Premier point pour fermer|Erster Punkt schließt|Primer punto para cerrar|Primo punto per chiudere
Center|Centre|Mitte|Centro|Centro
Circle|Cercle|Kreis|Círculo|Cerchio
Direction|Direction|Richtung|Dirección|Direzione
Double-click|Double-clic|Doppelklick|Doble clic|Doppio clic
Zoom at pointer|Zoom au pointeur|Zoom am Zeiger|Zoom en el puntero|Zoom sul puntatore
Fill|Remplir|Füllen|Rellenar|Riempi
Space|Espace|Leertaste|Espacio|Spazio
Undo|Annuler|Rückgängig|Deshacer|Annulla
Redo|Rétablir|Wiederholen|Rehacer|Ripeti
Ctrl|Ctrl|Strg|Ctrl|Ctrl
Ctrl+Shift|Ctrl+Maj|Strg+Umschalt|Ctrl+Mayús|Ctrl+Maiusc
Pen +|Plume +|Stift +|Pluma +|Penna +
Pen −|Plume −|Stift −|Pluma −|Penna −
Resume|Reprendre|Fortsetzen|Continuar|Riprendi
Join|Joindre|Verbinden|Unir|Unisci
temporary|temporaire|temporär|temporal|temporaneo
Layer name|Nom du calque|Ebenenname|Nombre de capa|Nome livello
Background|Arrière-plan|Hintergrund|Fondo|Sfondo
Pixel mask|Masque pixels|Pixelmaske|Máscara de píxeles|Maschera pixel
copy|copie|Kopie|copia|copia
Show / hide {0}|Afficher / masquer {0}|{0} ein-/ausblenden|Mostrar u ocultar {0}|Mostra o nascondi {0}
Isolate {0}|Isoler {0}|{0} isolieren|Aislar {0}|Isola {0}
Protect transparency of {0}|Protéger la transparence de {0}|Transparenz von {0} schützen|Proteger transparencia de {0}|Proteggi trasparenza di {0}
Protected layer · view only.|Calque protégé · affichage uniquement.|Geschützte Ebene · nur Ansicht.|Capa protegida · solo lectura.|Livello protetto · sola lettura.
Use Shape Builder (F) to turn regions into a pixel mask.|Shape Builder (F) transforme les régions en masque pixels.|Erstelle mit der Formerstellung (F) eine Pixelmaske aus den Bereichen.|Convierte regiones en una máscara con el Creador de formas (F).|Usa Crea forme (F) per trasformare aree in una maschera pixel.
Pixel mask · raster tools edit this layer.|Masque pixels · les outils raster agissent sur ce calque.|Pixelmaske · Rasterwerkzeuge bearbeiten diese Ebene.|Máscara de píxeles · las herramientas de píxeles modifican esta capa.|Maschera pixel · gli strumenti raster agiscono su questo livello.
Show the path layer to edit it.|Affichez le calque de tracés pour le modifier.|Blende die Pfadebene zum Bearbeiten ein.|Muestra la capa de trazados para editarla.|Mostra il livello tracciati per modificarlo.
Select a visible pixel layer for this tool.|Sélectionnez un calque pixels visible pour cet outil.|Wähle für dieses Werkzeug eine sichtbare Pixelebene.|Selecciona una capa de píxeles visible para esta herramienta.|Seleziona un livello pixel visibile per questo strumento.
Select a visible pixel layer to transform.|Sélectionnez un calque pixels visible à transformer.|Wähle eine sichtbare Pixelebene zum Transformieren.|Selecciona una capa de píxeles visible para transformar.|Seleziona un livello pixel visibile da trasformare.
The selected mask is empty.|Le masque sélectionné est vide.|Die ausgewählte Maske ist leer.|La máscara seleccionada está vacía.|La maschera selezionata è vuota.
Selected paths · {0}|Tracés sélectionnés · {0}|Ausgewählte Pfade · {0}|Trazados seleccionados · {0}|Tracciati selezionati · {0}
Regions · {0} · Click or drag to add, Alt to remove, Enter to create the mask.|Régions · {0} · Clic ou glisser pour ajouter, Alt pour retirer, Entrée pour créer le masque.|Bereiche · {0} · Klicken oder ziehen zum Hinzufügen, Alt zum Entfernen, Eingabe für die Maske.|Regiones · {0} · Clic o arrastre para añadir, Alt para quitar, Intro para crear la máscara.|Aree · {0} · Clic o trascina per aggiungere, Alt per rimuovere, Invio per creare la maschera.
No regions found. Close a path or choose Enclosed regions.|Aucune région détectée. Fermez un tracé ou choisissez « Régions délimitées ».|Keine Bereiche erkannt. Schließe einen Pfad oder wähle „Umschlossene Bereiche“.|No hay regiones. Cierra un trazado o elige Regiones delimitadas.|Nessuna area trovata. Chiudi un tracciato o scegli Aree delimitate.
Pixel mask created. The paths remain editable.|Masque pixels créé. Les tracés restent éditables.|Pixelmaske erstellt. Die Pfade bleiben bearbeitbar.|Máscara de píxeles creada. Los trazados siguen siendo editables.|Maschera pixel creata. I tracciati restano modificabili.
No model found|Aucun modèle disponible|Kein Modell gefunden|No se encontró ningún modelo|Nessun modello trovato
Models ready · {0}|Modèles prêts · {0}|Verfügbare Modelle · {0}|Modelos listos · {0}|Modelli pronti · {0}
No mask buffer to save.|Aucun masque à enregistrer.|Keine Maske zum Speichern.|No hay máscara para guardar.|Nessuna maschera da salvare.
PNG encoding failed|Échec de l’encodage PNG|PNG-Kodierung fehlgeschlagen|Error al codificar PNG|Codifica PNG non riuscita
Mask cache save failed|Échec de la sauvegarde du masque en cache|Maske konnte nicht zwischengespeichert werden|Error al guardar la máscara en caché|Salvataggio maschera in cache non riuscito
No brushes|Aucun pinceau|Keine Pinsel|Sin pinceles|Nessun pennello
Custom brush loaded|Pinceau personnalisé chargé|Eigener Pinsel geladen|Pincel personalizado cargado|Pennello personalizzato caricato
Custom brush loaded · {0}|Pinceau personnalisé chargé · {0}|Eigener Pinsel geladen · {0}|Pincel personalizado cargado · {0}|Pennello personalizzato caricato · {0}
Failed to load custom brush.|Impossible de charger le pinceau.|Pinsel konnte nicht geladen werden.|No se pudo cargar el pincel.|Impossibile caricare il pennello.
No AI model selected.|Aucun modèle IA sélectionné.|Kein KI-Modell ausgewählt.|No se ha seleccionado un modelo de IA.|Nessun modello IA selezionato.
AI cutout in progress|Détourage IA en cours|KI-Freistellung läuft|Recorte con IA en curso|Scontorno IA in corso
AI cutout complete|Détourage IA terminé|KI-Freistellung abgeschlossen|Recorte con IA completado|Scontorno IA completato
Merge with current mask|Fusion avec le masque actuel|Mit aktueller Maske zusammenführen|Combinar con máscara actual|Unisci alla maschera attuale
Finish the current action before saving.|Terminez le geste en cours avant de sauvegarder.|Beende die aktuelle Aktion vor dem Speichern.|Termina la acción antes de guardar.|Termina l’azione prima di salvare.
Mask and layers saved.|Masque et calques sauvegardés.|Maske und Ebenen gespeichert.|Máscara y capas guardadas.|Maschera e livelli salvati.
Could not open the project.|Impossible d’ouvrir le projet.|Projekt konnte nicht geöffnet werden.|No se pudo abrir el proyecto.|Impossibile aprire il progetto.
Missing image.png. Use Edit Mask on the node.|image.png introuvable. Utilisez Edit Mask sur le node.|image.png fehlt. Nutze Edit Mask im Node.|Falta image.png. Usa Edit Mask en el nodo.|image.png mancante. Usa Edit Mask sul nodo.
Layers unavailable ({0}). Restored the merged mask.|Calques indisponibles ({0}). Masque fusionné restauré.|Ebenen nicht verfügbar ({0}). Zusammengeführte Maske wiederhergestellt.|Capas no disponibles ({0}). Máscara combinada restaurada.|Livelli non disponibili ({0}). Maschera unita ripristinata.
Incompatible project dimensions.|Dimensions de projet incompatibles.|Inkompatible Projektgröße.|Dimensiones de proyecto incompatibles.|Dimensioni del progetto incompatibili.
Invalid MaskPro project.|Projet MaskPro invalide.|Ungültiges MaskPro-Projekt.|Proyecto MaskPro no válido.|Progetto MaskPro non valido.
Missing background.|Background manquant.|Hintergrund fehlt.|Falta el fondo.|Sfondo mancante.
Missing base layer.|Calque de base manquant.|Basisebene fehlt.|Falta la capa base.|Livello base mancante.
Invalid layer type.|Type de calque invalide.|Ungültiger Ebenentyp.|Tipo de capa no válido.|Tipo di livello non valido.
Invalid mask size.|Taille de masque invalide.|Ungültige Maskengröße.|Tamaño de máscara no válido.|Dimensione maschera non valida.
Invalid paths.|Paths invalides.|Ungültige Pfade.|Trazados no válidos.|Tracciati non validi.
Invalid path coordinates.|Coordonnées de path invalides.|Ungültige Pfadkoordinaten.|Coordenadas de trazado no válidas.|Coordinate tracciato non valide.
Invalid transparency protection.|Protection de transparence invalide.|Ungültiger Transparenzschutz.|Protección de transparencia no válida.|Protezione trasparenza non valida.
Invalid vector protection.|Protection vectorielle invalide.|Ungültiger Vektorschutz.|Protección vectorial no válida.|Protezione vettoriale non valida.
Invalid layer IDs.|Identifiants de calques invalides.|Ungültige Ebenen-IDs.|Identificadores de capa no válidos.|ID livello non validi.`;
  const strings=new Map();
  for(const line of catalog.split('\n')){
    const row=line.split('|');
    strings.set(row[0],row);
    strings.set(row[1],row);
  }
  const key='maskpro.language';
  let index=0;
  try { index=Math.max(0,languages.indexOf(localStorage.getItem(key))); } catch {}
  function t(source,...args){
    if(source.startsWith('Ctrl+') && !strings.has(source))return t('Ctrl')+source.slice(4);
    const value=strings.get(source)?.[index] ?? source;
    return args.length ? value.replace(/\{(\d+)\}/g,(_,n)=>args[n]) : value;
  }
  const bindings=[],messages=new Map();
  function message(node,source,...args){
    if(!node)return;
    const value=t(source,...args);
    messages.set(node,{source,args,value});
    node.textContent=value;
    if(node.id==='status')node.title=value;
  }
  function mount(){
    const select=document.getElementById('language');
    const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
    while(walker.nextNode()){
      const node=walker.currentNode, raw=node.data, source=raw.trim();
      if(!strings.has(source) || node.parentElement.closest('#shortcutBar,#language,script,svg'))continue;
      bindings.push(()=>{node.data=raw.replace(source,()=>t(source));});
    }
    for(const element of document.querySelectorAll('[title],[aria-label],[placeholder]')){
      for(const attr of ['title','aria-label','placeholder']){
        const source=element.getAttribute(attr);
        if(strings.has(source))bindings.push(()=>element.setAttribute(attr,t(source)));
      }
    }
    function apply(){
      select.value=document.documentElement.lang=languages[index];
      bindings.forEach(update=>update());
      for(const [node,entry] of messages){
        if(!node.isConnected || node.textContent!==entry.value)messages.delete(node);
        else message(node,entry.source,...entry.args);
      }
    }
    apply();
    select.addEventListener('change',()=>{
      index=languages.indexOf(select.value);
      try {localStorage.setItem(key,select.value);} catch {}
      apply();select.blur();
      window.dispatchEvent(new Event('maskpro:language'));
    });
  }
  window.MaskProI18n={t,mount,message};
})();
