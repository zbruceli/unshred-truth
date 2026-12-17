# Reconstruction notes

I found **three documents** in the 8,064 × 6,048 photo. I used only `shreds.jpg` as evidence. The work took about 16 minutes, including the visual checks. The three grids use each of the 965 detected fragments once.

| File | Document | Grid | Pieces | Output size |
| --- | --- | --- | ---: | --- |
| doc_1.png | Gordon Pembury's letter to Lilian, dated 28 August 1988 | 53 × 8 | 424 | 2,480 × 3,508 |
| doc_2.png | Fernhollow Card Services specimen statement dated 28 June 2025 | 53 × 8 | 424 | 2,480 × 3,508 |
| doc_3.png | Landscape illustration with a dog and red ball by a white fence | 39 × 3 | 117 | 1,795 × 1,209 |

## Method

1. I separated the paper from the dark table, located the 11 rows of pieces in the photo and fitted each strip's position and tilt. I sampled along its edges to correct for rotation and the changing scale across the photo. The shorter and narrower pieces helped establish the grid dimensions.
2. I separated the colored illustration from the paper pages. I tested both orientations of the printed strips and grouped them by typeface, horizontal rules, and the heights of the text lines.
3. For the letter, I compared patches of split strokes at candidate joins with uncut print elsewhere in the same photo. I used a minimum-cost assignment to suggest neighbors, then checked the resulting sequences across multiple lines. For the statement, I used the blue band and rules, repeated date columns, and alignment of the decimal points. I checked the two columns of June dates separately against their cut digits.
4. For the illustration, I followed the roof, cloud, sun, hill, tree outlines, fence and dog. I matched the repeating light and dark pattern in the grass with the spacing of the fence posts to distinguish similar strips.
5. I used the photographed print and artwork for the PNGs. I normalized lighting and contrast, suppressed dark table edges and interpolated across narrow cuts. I used grayscale for the letter and sampled the blue ink to restore the statement's blue areas. The seams can soften or interrupt small strokes. I transcribed from the assembled images and enlarged fragment views, preserving the printed line breaks. I found no remaining unreadable words or numbers requiring [?].

## Confidence and limitations

**1. Letter — high confidence in the text and line order.** A horizontal cut runs through the line beginning “On the 27th of January”. The two halves agree across the page. The date, greeting and signature are legible. Fine punctuation and strokes on cut edges carry slightly more uncertainty.

**2. Statement — high confidence in the headings, address, transactions and summary.** The footer identifies it as fictional. The 18 positive purchases total 1,764.18. Applying the printed payment of 172.11 and refund of 45.88 to those purchases and the previous balance of 208.83 gives 1,755.02. This leaves 744.98 against the 2,500.00 limit. I used the arithmetic to check the visible figures. It cannot independently verify the account reference or individual dates. The asterisks are printed on the page. Tabs separate adjacent fields in the transcription. The payment row has a blank posted-date field and appears last on the page.

**3. Illustration — high confidence in the scene and the main joins.** There is no visible text, so doc_3.txt is empty. Some uninterrupted sky and repeating fence sections could exchange positions with little visible effect. Exact color and edge detail are less certain than the outlines.

**Margins and spacing.** The two paper grids contain 342 marked and 506 apparently blank pieces in total. I placed blank pieces by compatible dimensions. Their original page, position and orientation generally cannot be distinguished. Horizontal spacing across blank areas, particularly between statement columns, is approximate. The output sizes are inferred from the cut pattern.
