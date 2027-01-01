# Stage 9: changes from the instructor's review

Group 1: fixes that need no retraining. The snapshot is unchanged.

- **Subscripts** under the embedding bars were cut off by about 3 pixels in every domain. The
  drawing is taller.
- **Equations in the walkthrough** showed stray commas and exclamation marks on GitHub, whose
  Markdown drops the backslash of `\,` `\!` and `\;` before the math is typeset. They are gone,
  and a vitest case keeps them out.
- **Arc opacity** was scaled to the largest weight, so a uniform 1/16 was drawn fully solid. It
  now follows the weight itself and is solid from one half up. Over the sky the faintest arcs are
  drawn stronger than over sound and text, or they vanish against it.
- **The break-the-math buttons** moved by up to 42 pixels (64 in a narrow window). Removing the
  softmax dropped the arcs and the space kept for them, and the note under the buttons wrapped
  to a different number of lines. The arcs' space now stays, and all the notes are laid out in one
  place with one visible.
- **The score matrix** is blue for positive, brown for negative and neutral at zero, with a key,
  in place of gray with hatching. The pair passes the palette checks in both themes. Every hue
  not already taken is close to some role color for some readers: blue against α's violet is ΔE 6.3
  (light) and 5.3 (dark), and brown against Q's red is 5.7 and 9.9. The key and the separate plot
  carry the meaning.
- **The sky image.** The brightest pixel set white, so one cosmic ray (up to 940, against about 40
  for a star) left every galaxy nearly black. White is now the brightest pixel outside the
  cosmic rays' patches, and the display stretch is 3, not the features' 10. Features keep 10: at 3
  attention's margin over the uniform average fell from 20.5 points to 17.0.
