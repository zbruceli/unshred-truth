# Reconstruction of the letter dated 14 March 1987

The reconstruction and checks took about **4 minutes** of elapsed time. I used only the supplied scan as evidence for the text. All 15 printed lines were legible, so the transcription contains no `[?]` markers. It preserves the printed line endings and paragraph breaks.

## Method

1. I separated the light paper from the dark background and fitted a rotated rectangle to each of 424 pieces. I corrected each tilt and excluded the background when resampling the edges. I found 134 pieces with ink and 290 blank pieces.
2. I used letter orientation and the heights of the printed lines to group the inked pieces into four horizontal bands. The text baselines repeat every 75 pixels, with larger gaps between paragraphs. I turned 65 inked pieces by 180 degrees.
3. To rank possible neighbors, I compared the shapes on either side of each proposed join with intact samples of print inside the pieces. I used a minimum-cost assignment to find sequences, then inspected the joins across all lines on each piece. I corrected one upside-down piece where parts of “because,” “what I” and “outside” aligned together. The upper and lower halves of the line beginning “Two people got out.” linked the two middle bands.
4. I placed every piece exactly once in a 53-column, 8-row grid. The full-size paper regions measure about 45 × 470 pixels. Allowing two pixels between pieces and accounting for the narrow right column and short bottom row gives a 2480 × 3508 pixel A4 image at 300 dpi.
5. I linearly interpolated the two-pixel gaps from the adjacent scan pixels. No text was retyped into the image. I read the assembled lines, checked the split lettering with the gaps visible, and compared the transcription with Tesseract OCR of the finished page. The two readings matched exactly, including punctuation.

## Confidence

| Part | Confidence | Evidence and limits |
| --- | --- | --- |
| Date and greeting | High | Seven pieces show “14 March 1987” and “Dear Walter,” with matching split letters. |
| First paragraph | High | Three lines align, including the joins through “Tuesday” and “ninth.” |
| Second paragraph | High | The horizontal cut crosses most letters on one line. Both halves are present across the page. “Fenwick Row,” “canvas bag” and “three cigarettes” are readable. |
| Third and fourth paragraphs | High | The print shows the hyphen in “forty-two,” the date reference “the ninth” and the words “pump four.” |
| Closing and name | High | The closing and “Margaret Ellery” align with the last paragraph on the same pieces. |
| Overall layout | High for relative spacing, moderate for absolute margins | I placed the date near the top and centered the widest text band approximately, leaving five blank columns on each side. Blank paper allows other offsets. |
| Blank pieces and cut edges | Indeterminate for individual blank positions | I assigned blank pieces by size. Their original order and orientation cannot be distinguished. The interpolated pixels at the cuts are estimates. |

## Inspection files

[The assembly with gaps visible](work/unfilled.png) preserves the joins before interpolation. The [placement grid](work/placement.txt) lists piece numbers in page order. Numbers count from 1 across each row of the source scan, starting at the top left. A negative number indicates a half-turn after straightening.
