# Specimens

Specimen sheets (`spec.png`) made from scans, photos and fonts during development. Each is
a 16×6 grid of 128-pixel cells in CHARSET order (`!` to `~`), with blank cells for
characters the source doesn't show, ready for `encode`, `refine` or `finetune`:

```bash
python -m fontspace finetune specimens/hit-parade.png -o hit-parade.pt
```

| File | Source |
|---|---|
| black-face.png | black-face capitals, from a scan |
| cartoon.png | cartoon-style outline capitals, from a scan |
| comic-strip-lettering.png | hand lettering from the balloons of a 1960s newspaper comic strip: ! , ? A B D E F G H I J K L M N O P R S T U V W Y (the bold italic emphasis words left out; one line per balloon row, rows scaled to one cap height) |
| dunstable-luton-a505.png | a British trial direction sign (Dunstable / Luton / A505), white on dark, with oldstyle figures: 0 5 A D L a b e l n o s t u (the 5 descends below the baseline and the 0 is x-height; pinholes and speckle from the reflector buttons in A505 filled) |
| ggb-sign.png | sign lettering, from a photo |
| ggb-sign-2.png | the same lettering, from a second image |
| helen-keller-handwriting.png | Helen Keller's square hand, written on a grooved board, from both pages of a letter: , - . H I K L N S T a b c d e f g h i k l m n o p r s t u v w y (from whole words of the letter and signature, at full resolution; for each letter the most typical of its instances, up to 45 for e; caps at 0.40 of the cell rather than 0.47 so the long descenders fit)
| times-bad-photocopy.png | Times Roman from a badly photocopied 1973 Unix manual page (sh(I)), thickened and fused, with the f's crossbar and the counters copied away: ( ) , . 1 9 ; < > ? A E F I M O S \ a b c d e f g h i j k l m n o p r s t u v w x y z | (only letters that stood clear of their neighbours, the most typical of up to 76 each; the fi and ff ligatures, italic words and curly quotes left out, and hyphens and asterisks, which the copy turned into dots)
| letter-spirit-benzene.png | Benzene, a gridfont from the Letter Spirit project, every letter made of straight and diagonal strokes on a small lattice: a-z (lowercase only; scaled so the ascenders reach cap height, since its ascenders are nearly twice its x-height) |
| letter-spirit-square-curl.png | Square Curl, a Letter Spirit gridfont of square spirals, horizontal and vertical strokes only: a-z (lowercase only; scaled so the ascenders reach cap height) |
| viking-logo.png | the Viking appliance logo, a heavy flared serif with a backwards V (its thick stroke on the right): G I K N V (letters joined by their serifs split at the narrowest point; the second I, since the V covers part of the first; the V kept at its size in the logo, about 1.35 times the cap height and reaching below the baseline) |
| hendersons-sign-painter-roman.png | roman capitals from Henderson's sign painter book |
| fhwa-series-a.png | FHWA Series A highway lettering: capitals and digits only, as the lower case is unattested |
| hit-parade.png | Hit Parade capitals and lowercase |
| la-signs.png | Los Angeles sign lettering, from screenshots |
| nancy-comic-lettering.png | the balloon lettering of a 1961 Nancy comic strip, whose D alone has serifs: - A C D E G H I J K L M N O P R S T U V W Y (the bold FLY left out; rows scaled to one cap height) |
| new-york-12.png, new-york-24.png, new-york-blend.png | rendered from the New York font's 12 and 24 point optical sizes, and a blend |
| north-cape-cruise.png | the capitals of a 1928 Raymond-Whitcomb North Cape Cruise poster, with its H like a T with a hooked right leg: & , - . : A B C D E F G H I K L M N O P R S T U V W Y (from the lines whose letters stand apart, each the most typical of its occurrences in the larger lines; K, S and the P of CAPE from the red lines; U V : , from the pale teal line, so lighter; every line scaled to one cap height) |
| palo-alto-signs.png | Palo Alto street-sign lettering |
| prince-valiant.png | Prince Valiant capitals (the crop in valiant.zip) |
| prince-valiant-earlier-crop.png | an earlier Prince Valiant crop |
| series-d-square.png | square-letter Series D sign capitals and digits |
| ups-1950s.png | 1950s UPS lettering |
| palatino-book-page.png | a Palatino variant, from a photographed book page: 42 characters (straightened lines; each glyph the most typical of its occurrences) |
| brandes-printing.png | Brandes Printing Co. building sign: A B C D E G I N O P R S T . |
| broadway-melody-1940.png | title lettering of the film Broadway Melody of 1940: B M a d e f l o r w y 0 1 4 9 ("of 1940", lettered smaller, scaled up and thinned to the same stroke weight) |
| animal-litter-sign.png | small lettering of a "Remove Animal Litter" street sign, from a photo with the perspective corrected: $ ' , . 0 1 2 8 9 A B C D E F I J L M N O P R S T U V W X Y (each the most typical of its occurrences; 1 8 9 from a smaller line, scaled up and narrowed to the main lines' proportions) |
| animal-litter-sign-headline.png | the large lettering of the same sign: A E I L M N O R T V (R from LITTER and M from REMOVE, the cleanest instances; the O's rust-streaked counter cleared to the rectangle it is) |
| oh-mary-red-capitals.png | red capitals of an "Oh, Mary!" theater sign: A C D E F H I K L M N O R S T U Y (from three lines of different sizes, scaled to the largest; M O Y I only from the smallest) |
| oh-mary-title.png | the black title lettering of the same sign: ! ' , A H M O R Y (' is one half of the closing curly quote) |
| trucks-sign-bold.png, trucks-sign-condensed.png, trucks-sign-wide.png | the three widths and weights of a "Trucks Prohibited Over 3/4 Ton" sign, from a photo with the perspective corrected: bold C K R S T U (TRUCKS), condensed B D E H I O P R T (PROHIBITED), wide E N O R T V and 3 4 (OVER TON; the fraction's numerals scaled up to cap height) |
| no-stopping-sign.png | "No Stopping Any Time" sign, from a photo with the perspective corrected: A E G I M N O P S T Y (the E's scratched lower stem rebuilt from its clean parts; the reversed-out NO left out) |
| oakland-street-signs.png | two classic white-on-black Oakland overhead street signs (12TH ST / 14TH ST AND SOUTHERLY / NORTHERLY; 1ST AVE, E. 14TH ST, E. 12TH ST): . 1 2 4 A E H L N O R S T U V Y (each the most typical of its occurrences, the two photos scaled to one cap height; the superscripts and the smaller AND left out; the A's left leg, cut by a panel seam, rebuilt as the mirror of its right) |
| old-town-attention-sign.png | hand-lettered body text of an "Attention" sign in Old Town San Diego, from a photo with the perspective corrected: , . A B C D E F G H I K L M N O P R S T U V W Y (first paragraph only; each the most typical of up to seven clean occurrences, leaving out ones crossed by grass; the italic NO WAY left out) |
| math-and-design.png | "Math & Design" sign lettering: & D M a e g h i n s t (double-storey a, binocular g) |
| parking-stopping-signs.png | the condensed PARKING and STOPPING of two "No Parking" / "No Stopping" signs, from photos with the perspective corrected, scaled to one cap height: A G I K N O P R S T (the A's apex, under a bolt, rebuilt by extending its strokes; a drill hole in the G's stroke filled) |
| arbuckle-lettering.png | hand-inked heavy Western (Tuscan-style) ARBUCKLE lettering: A B C E K L R U |
| corner-anytime-sign.png | the wider CORNER ANYTIME of the same No Parking sign as parking-stopping-signs.png: A C E I M N O R T Y |
| disabled-parking-sign.png | a condensed "Parking by disabled permit only / tow-away zone" sign: $ - 0 2 5 A B D E F G I K L M N O P R S T U W Y Z (each the most typical of its occurrences, lines scaled to one cap height; the O from ONLY, scratches across the F filled) |
| does-your-mother-know.png | a disco-style inline (striped) display face, DOES YOUR MOTHER KNOW in pink on a dark ground: D E H K M N O R S T U W Y (each the most typical of its occurrences; the stripes of each letter grouped by position, and the letters placed in their cells directly, since the extractor splits the striped H, K and M at their inner gaps) |
| hand-lettered-closed-sign.png | a hand-lettered "closed due to coronavirus" shop sign on lined paper, with its slashed e: , - / 0-6 8 9 C D P T W a b c e h i k l m n o p q r s t u v y |
| pennsylvania-historical-markers.png | body text of two Pennsylvania historical markers in the same face (gold on navy): most glyphs from the McAllister family marker, B D I L P from the Mason–Dixon survey marker, scaled to a common cap height |
| pupusas-sign.png | the hand-painted body text (not the title or prices) of a pupuseria menu board, white on blue: & . A B C E F G H I J K L M N O P R S T U W X Z (each the most typical of its occurrences, words scaled to one cap height on a sloped baseline) |
| pupusas-swash-lettering.png | the stencilled swash capitals of a pupusa stand's sign (PUPUSAS, ALL BRING CHEESE!!), black on red: ! A B C E G H I L N P R S U (P and U from the title; each word scaled to one cap height, specks of glare filled) |
| san-francisco-park-at-90-degrees.png | two photos of the classic white-on-green San Francisco PARK AT 90 DEGREES sign: 0 9 A D E G K P R S T (each the most typical of its occurrences, every word scaled to one cap height) |
| ray-ban-logo-normalized.png | the Ray-Ban logo: B R a n y, with the lowercase scaled up to an ordinary x-height (in the logo it is much smaller than the capitals) |
| tektura-kobyli.png | Tektura, from the Kobylí na Moravě station sign: A B E I K L M N O R V Y (accents of Í and Ě left off) |
| with-the-beatles.png | the lowercase title and stereo/mono labels of the With the Beatles LP cover: a b e h i l m n o r s t w (m and n from the mono pressing's smaller label, the rest from the stereo one; each the most typical of its occurrences, every word scaled to one height, the caps assumed a little below the ascenders) |
| cw-studio-malenia.png | the hairline titles of two CW Studio Malenia progress videos, set in the Manifesto typeface (befonts.com/manifesto-font.html): / 1 3 4 A C D E G I L M N O P R S T U W (light-on-dark, inverted; oldstyle 1 and descending 4 kept at their own heights; each the most typical of its occurrences, every line scaled to one cap height) |
| charlie-chaplin-in-the-movies.png | the outlined title of the 1917 Charlie Chaplin in the Movies book cover: C M a e h i l n o p r s t v (each letter the cream fill grown by half its dark outline; n and t from the smaller, heavier "in the"; the Movies s is a swash; each the most typical of its occurrences, every line scaled to one x-height) |
| perfect-dentifrice.png | the headline of a "A Perfect Dentifrice and a Perfect Package" toothpaste ad, with its high crossbars and the short ascender of the d: A D P a c d e f g i k n r t (d, the only one, from the letterspaced "and"; the g's bowl cut flat where it rests on the frame; each the most typical of its occurrences, every line scaled to one x-height) |
| thomson-drive-closed-sign.png | a painted "Thomson Drive Closed at Littler Drive / Use Alternative Route" road sign, from a photo with its perspective corrected: A C D E H I L M N O R S T U V (each line straightened by its own slope, under 1 degree; U from ROUTE, with the bolt under its bowl cut away, as USE's has glare in its bowl; DRIVE's chipped I left out; each the most typical of its occurrences, every letter scaled to its own cap height) |
| beatles-hits.png | the condensed sans subtitle "The Beatles' Hits" from a record cover, with its very tall x-height (0.81 of the cap height): B H T a e h i l s t ' (the paper's uneven light evened out first; each the most typical of its occurrences, every line scaled to one cap height) |
| strand-theater-sign.png | the white channel letters of a Strand theater sign, squared-off with an angular S: S a d n r t (each letter's whole white silhouette, its visible sides included, with the rivets, neon tubes and dents filled in and the counters of a and d kept; one cap height for all) |
| ray-guns-button.png | the heavy sans (probably Koloss) of a "Ray Guns are not Just the Future" button, with its t whose crossbar is a flag sloping off the top of the stem: F G J R a e h n o r s t u y (from a crisp upscale of a small photo; each the most typical of its occurrences, every line scaled to one x-height, x-height 0.75 of the cap height) |
| maple-sugar-comic.png | hand lettering from the word balloons of a 1950s comic panel ("This maple sugar is dreamy..."): A C D E F G H I L M N O P R S T U V W Y and " ' , . (each the most typical of its occurrences, every line scaled to one cap height; the I is the plain one of the words, not the crossbarred one the letterer kept for the pronoun) |
| freaks-midway-title.png | the light-on-dark intertitle lettering of a film ("...and the Midway, with the greatest aggregation of living freaks ever gathered together"), with its huge looped g, its w and v drawn as loops, and a hooked f: M a d e f g h i k l n o r s t v w y , . (letters joined by serifs and by g loops cut apart at their thinnest points; the k cut from "eak"; each the most typical of its occurrences, every line scaled to one x-height, x-height 0.54 of the M.  Set smaller than usual, cap height 0.35 of the cell, so that the g's loop, which hangs as far below the baseline as the x-height is tall, fits in the cell) |
| ludlow-karnak-medium.png | Ludlow 30-M Karnak Medium, a slab serif with a single-storey a and g, from the 60 and 72 point showings of a Ludlow Typograph specimen page: 1 2 3 A D E I K L M N R S T U a b c d e g h i l m n o p r s t u y (each the most typical of its occurrences, each size scaled to its own cap height) |
| times-semi-bold.png | Times Semi Bold, from the 18 to 72 point showings on page 120 of a 1962 Typefounders of Chicago (Neon Type Division) specimen book, with T S e i l m o s from a one-line "Times Semi Bold 12" showing: 0 1 2 3 4 5 6 7 8 9 . : ? A B C D E F G S T a b c d e f g i l m o s (each the most typical of its occurrences, each line scaled to its own cap height); the ? is the face's own, unusual one |
| goodside-logo.png | The "Goodside" wordmark, a heavy high-contrast serif with a G whose crossbar runs out past its bowl: G d e i o s (scaled to the d's ascender, which the G's top overshoots) |
| romanian-book-italic.png | An old-style italic set as the text of a Romanian book page on Mérimée, photographed on a curve with faint print at the left of each line: 0 1 2 6 8 , - . : A B C D E G H J L M N O P R S V W a-j l-v x y z (diacritics left off; each the most typical of up to nine occurrences, each scaled by the x-height and sloped baseline of the letters around it). Its z is upright and even in stroke, and may come from another font; perhaps also m and n. Try `--holdout z` (or `mnz`) |
| remington-1895-sans.png | The capitals-only sans typewriter face of an 1895 Remington type specimen booklet (scans of pages 2, 6, 7 and 10): ! ' , - . ; 2 5 7 8 A-I K-Y (no J or Z in the text; the 1 typed in a date is its I). Cut by the typewriter's fixed pitch and matched to a transcription; each the most typical of its copies on the best page that shows it |
| remington-1895-serif.png | The capitals-only serif typewriter face of the same booklet (pages 8 and 11; page 3's card is too heavily inked to use): ! ' , - . ; A-I K-P R-W Y, taken from page 8 where it shows them (page 11 is faint). Its M and W are broken up in the scans |

`finetune` notes: plain fonts whose lowercase grows feet or serifs (Series D) do better with
`--keep-sure 0.5`. Broadway Melody's B and M are title swashes: finetune with `--holdout BM`, or every
capital gets a looped stroke superimposed on its plain form.
